"""Use the frozen B00 geometry to measure which shadow casters are observed."""

from argparse import REMAINDER, ArgumentParser
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from diff_gaussian_rasterization import _C

from tennis_s1.__main__ import Measurements
from tennis_s1.fit import model_from_checkpoint, require_completed
from tennis_s1.inputs import Pinhole, captured_cameras, digest, read_json, synthetic_cameras
from tennis_s1.optics import caster_mask, field, light_coordinates, shadow_map, weather_box_mask
from tennis_s1.relight import read_receiver_plan, receiver_domain, sun_samples
from tennis_s1.shadow_probe import disk_visibility, distribution, in_unobstructed_interior, matching_blockers, project


LIGHT_ID = "a000-e45-i125"
THRESHOLDS = (0.0, 0.001, 0.01, 0.05, 0.1)


def raster(camera, fields, degree, peak=None):
    xyz, opacity, scale, rotation, normal, albedo, roughness, metallic, sh = fields
    empty = xyz.new_empty(0)
    return _C.rasterize_gaussians(
        xyz.new_zeros(3), xyz, empty, opacity, normal, albedo, roughness, metallic, scale, rotation,
        empty, sh, camera.camera_center, camera.world_view_transform, camera.full_proj_transform,
        1.0, math.tan(camera.FoVx / 2), math.tan(camera.FoVy / 2), camera.image_height, camera.image_width,
        degree, False, False, False, False, camera.znear, 0.0, peak,
    )[1]


def check_compositing(device):
    pinhole = Pinhole("check", np.array([[12., 0., 6.], [0., 11., 5.], [0., 0., 1.]]),
                      np.eye(3), np.zeros(3), 13, 11)
    camera = pinhole.camera()
    xyz = torch.tensor([[0., 0., 2.], [0., 0., 3.], [0., 0., -1.]], device=device)
    opacity = xyz.new_tensor([[0.4], [0.5], [0.9]])
    scale = xyz.new_tensor([[0.15] * 3, [0.225] * 3, [0.1] * 3])
    rotation = xyz.new_tensor([[1., 0., 0., 0.]] * 3)
    fields = (xyz, opacity, scale, rotation, xyz.new_zeros((3, 3)), xyz.new_ones((3, 3)),
              xyz.new_zeros((3, 1)), xyz.new_zeros((3, 1)), xyz.new_ones((3, 1, 3)))
    maximum = xyz.new_zeros(3)
    observed_rgb = raster(camera, fields, 0, maximum)
    torch.testing.assert_close(maximum, xyz.new_tensor([0.4, 0.3, 0.0]), atol=2e-6, rtol=0)
    torch.testing.assert_close(observed_rgb, raster(camera, fields, 0), atol=0, rtol=0)
    return maximum.tolist()


def ground_coordinates(plan, matrix):
    axes = [
        torch.linspace(-extent, extent, int(2 * extent / 0.035) + 1, device=matrix.device)
        for extent in plan["playable_half_extent_m"]
    ]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    xy = grid.flatten(0, 1)
    points = project(torch.cat((xy, torch.zeros_like(xy[:, :1])), -1), matrix)
    return grid, xy, points


def crossing_ids(points, region, casters, original_ids, axis, receivers, settings, bias, reference):
    size = settings["resolution"]
    padding = settings["padding_scene_units"]
    keep = caster_mask(axis, receivers, casters[0], casters[2], size, padding)
    selected = tuple(v[keep] for v in casters)
    center = shadow_map(axis, receivers, selected, size, padding)
    texel, inside, depth = light_coordinates(points, center)
    u, v = texel.floor().long().clamp(0, size - 1).unbind(-1)
    first = center[2][v, u]
    blocked = inside & region & (first > 0) & (depth - bias > first)
    matched, unmatched, ambiguous = matching_blockers(first[blocked], center, selected)
    index, occurrences = original_ids[keep][matched].unique(return_counts=True)
    observed = dict(shadow_probes=int(blocked.sum()), unmatched=unmatched, ambiguous=ambiguous,
                    matched=len(matched), distinct_gaussians=len(index))
    if any(observed[key] != reference[key] for key in observed):
        raise ValueError(f"Cannot reproduce the frozen shadow crossings: {observed}")
    return index, occurrences, observed


def coordinates_in_court(positions, scene_from_court):
    return project(positions.double(), torch.linalg.inv(scene_from_court.double()))


def camera_centres(cameras, matrix):
    positions = np.stack([-camera.R.T @ camera.t for camera in cameras.values()])
    return coordinates_in_court(torch.as_tensor(positions, device=matrix.device), matrix)


def closest_camera(points, centres, ids):
    distance, closest = torch.cdist(points, centres).min(dim=1)
    unique, counts = closest.unique(return_counts=True)
    counts_by_camera = {ids[i]: count for i, count in zip(unique.tolist(), counts.tolist(), strict=True)}
    return {"distance_m": distribution(distance), "nearest_counts_by_camera": counts_by_camera}, closest, distance


def contribution_distribution(weights):
    return {
        "max_alpha_times_transmittance": distribution(weights),
        "zero_count": int((weights == 0).sum()),
        "count_below_threshold": {str(limit): int((weights < limit).sum()) for limit in THRESHOLDS[1:]},
    }


def scan_captures(model, fields, captures, blockers):
    xyz = fields[0]
    weights = xyz.new_zeros(len(xyz))
    view_max = weights.clone()
    peak_camera = torch.full((len(xyz),), -1, dtype=torch.int32, device=xyz.device)
    scores = []
    started = perf_counter()
    for idx, pinhole in enumerate(captures.values()):
        camera = replace(pinhole, image=None).camera()
        raster(camera, fields, model.active_sh_degree, view_max.zero_())
        peak_camera.masked_fill_(view_max > weights, idx)
        torch.maximum(weights, view_max, out=weights)
        scores.append(view_max[blockers].sum())
    torch.cuda.synchronize()
    if not torch.isfinite(weights).all() or weights.max() > 0.99:
        raise ValueError("Invalid capture contribution scan")
    return weights, peak_camera, torch.stack(scores).tolist(), perf_counter() - started


def projected_centres(points, camera):
    xyz = points @ points.new_tensor(camera.R).T + points.new_tensor(camera.t)
    uvw = xyz @ points.new_tensor(camera.K).T
    return torch.cat((uvw[:, :2] / uvw[:, 2:3], xyz[:, 2:3]), dim=1).cpu().numpy()


def record_images(output, model, fields, captures, selected, blocker_ids):
    keep = torch.ones(len(fields[0]), dtype=torch.bool, device=fields[0].device)
    keep[blocker_ids] = False
    without = tuple(values[keep] for values in fields)
    rows = []
    for capture in selected:
        pinhole = captures[capture]
        camera = replace(pinhole, image=None).camera()
        for key, samples in (("3dgs", fields), ("removed", without)):
            rgb = raster(camera, samples, model.active_sh_degree)
            rgb = rgb.permute(1, 2, 0).clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
            Image.fromarray(rgb).save(output / f"{capture}-{key}.png")
        rows.append(projected_centres(fields[0][blocker_ids], pinhole))
    return np.stack(rows)


def sensitivity(lights, thresholds, weights, casters, points, xy, receivers, plan, settings, bias, reference):
    size, padding = settings["resolution"], settings["padding_scene_units"]
    rows = {}
    target = None
    for key, light in lights.items():
        sun = xy.new_tensor(light["direction_to_sun_in_court"])
        rays, strengths = sun_samples(light, points.device)
        region = in_unobstructed_interior(xy, plan, sun)
        results = {}
        for cutoff in thresholds:
            keep = weights >= cutoff
            subset = tuple(values[keep] for values in casters)
            maps = [shadow_map(ray, receivers, subset, size, padding, crop_casters=True) for ray in rays]
            vis, coverage = disk_visibility(points, maps, strengths, bias)
            med = float(torch.quantile(vis[region], 0.5))
            clear = float((vis[region] >= 0.9).float().mean())
            results[str(cutoff)] = {
                "casters_in_box": len(subset[0]), "median": med, "fraction_ge_0_9": clear,
                "coverage": float(coverage[region].float().mean()),
            }
            if cutoff == 0:
                old = reference["lights"][key]["weather_box"]["ground"]
                if (abs(med - old["visibility_interior"]["p50"]) > 1e-6
                        or abs(clear - old["fraction_interior_visibility_ge_0_9"]) > 1e-6):
                    raise ValueError(f"The original caster rule changed for {key}")
                if key == LIGHT_ID:
                    target = (vis.cpu().numpy(), coverage.cpu().numpy(), region.cpu().numpy())
        rows[key] = results
    if target is None:
        raise ValueError("The failed light was absent from the sensitivity sweep")
    return rows, target


@torch.no_grad()
def observe(request, reference, out, metric):
    model, saved = model_from_checkpoint(request["geometry"])
    require_completed(saved, "geometry")
    if saved["iteration"] != 30000 or saved["geometry_sha256"] != reference["geometry_sha256"]:
        raise ValueError("Observation diagnostic requires the exact measured 30,000-update geometry")
    del saved
    fields = (*field(model), model.get_normal, model.get_albedo, model.get_roughness,
              model.get_metallic, model.get_features)
    xyz = fields[0]
    fixture_maxima = check_compositing(xyz.device)
    plan = read_receiver_plan(request["shadow"]["receiver_plan"])
    matrix = torch.as_tensor(plan["nht_from_reference_court"], dtype=torch.float64, device=xyz.device)
    grid, xy, points = ground_coordinates(plan, matrix.float())
    receivers, _ = receiver_domain(request["shadow"], fields[:4], plan)
    in_box = weather_box_mask(xyz, plan)
    box_ids = in_box.nonzero().flatten()
    casters = tuple(values[box_ids] for values in fields[:4])
    lights = {
        key: read_json(Path(request["lights"]) / f"{key}.json", "court_weather_sun_light_v1")
        for key in reference["lights"]
    }
    light = lights[LIGHT_ID]
    bias = request["shadow"]["bias_metres"] * request["config"]["scene_units_per_metre"]
    blockers, crossing_counts, matched = crossing_ids(
        points, in_unobstructed_interior(xy, plan, xyz.new_tensor(light["direction_to_sun_in_court"])),
        casters, box_ids, xyz.new_tensor(light["direction_to_sun_in_nht_scene"]), receivers,
        request["shadow"], bias, reference["lights"][LIGHT_ID]["weather_box"]["ground"]["center_shadow_blockers"],
    )
    scene = Path(request["config"]["scene"])
    captured, _ = captured_cameras(scene)
    captures = captured["train"]
    calibration = synthetic_cameras(scene, "calibration")
    if len(captures) != 429 or len(calibration) != 32 or len(box_ids) != reference["gaussians_in_weather_box"]:
        raise ValueError("The expected camera or weather-box inventory changed")
    positions = coordinates_in_court(xyz[blockers], matrix)
    capture_centres = camera_centres(captures, matrix)
    calibration_centres = camera_centres(calibration, matrix)
    all_centres = torch.cat((capture_centres, calibration_centres))
    dist_capture, near_capture, ds_capture = closest_camera(positions, capture_centres, list(captures))
    dist_calibration, near_calibration, ds_calibration = closest_camera(positions, calibration_centres, list(calibration))
    dist_all, near_all, ds_all = closest_camera(
        positions, all_centres, [*(f"captured/{i}" for i in captures), *(f"calibration/{i}" for i in calibration)]
    )
    weights, peak_camera, scores, elapsed = scan_captures(model, fields, captures, blockers)
    score_by_camera = dict(zip(captures, scores, strict=True))
    selected = sorted(captures, key=lambda key: (-score_by_camera[key], key))[:2]
    projections = record_images(out, model, fields, captures, selected, blockers)
    sweep, (visible, covered, region) = sensitivity(
        lights, THRESHOLDS, weights[box_ids], casters, points, xy, receivers, plan, request["shadow"], bias, reference,
    )
    np.savez_compressed(
        out / "arrays.npz", blocker_ids=blockers.cpu().numpy(), positions_m=positions.cpu().numpy(),
        crossing_counts=crossing_counts.cpu().numpy(),
        blocker_opacity=fields[1][blockers, 0].cpu().numpy(), capture_centres_m=capture_centres.cpu().numpy(),
        calibration_centres_m=calibration_centres.cpu().numpy(),
        scene_max_weights=weights.cpu().numpy(), peak_camera=peak_camera.cpu().numpy(),
        box_ids=box_ids.cpu().numpy(), nearest_capture=near_capture.cpu().numpy(),
        nearest_capture_m=ds_capture.cpu().numpy(), nearest_calibration=near_calibration.cpu().numpy(),
        nearest_calibration_m=ds_calibration.cpu().numpy(), nearest_any=near_all.cpu().numpy(),
        nearest_any_m=ds_all.cpu().numpy(), projected_centres=projections, court_grid_m=grid.cpu().numpy(),
        court_visibility=visible.reshape(grid.shape[:2]), court_coverage=covered.reshape(grid.shape[:2]),
        court_interior=region.reshape(grid.shape[:2]),
    )
    result = {
        "schema": "tennis_s1_capture_observation_v1", "light_id": LIGHT_ID,
        "geometry_sha256": reference["geometry_sha256"], "gaussians": len(xyz),
        "capture_ids": list(captures), "calibration_ids": list(calibration),
        "crossing_replay": matched, "compositing_fixture": fixture_maxima,
        "nearest_capture": dist_capture, "nearest_calibration": dist_calibration, "nearest_combined": dist_all,
        "blockers": contribution_distribution(weights[blockers]),
        "all_gaussians_in_weather_box": contribution_distribution(weights[box_ids]),
        "scan_wall_s": elapsed, "selected_captures": selected, "capture_scores": score_by_camera,
        "sensitivity": sweep,
    }
    with (out / "observation.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    metric.update(captures=len(captures), gaussians=len(xyz), blocker_gaussians=len(blockers),
                  output_bytes=sum(p.stat().st_size for p in out.iterdir() if p.is_file()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nht-only", action="store_true", help="Render references for a completed capture scan")
    parser.add_argument("--nht-reference-command", nargs=REMAINDER, required=True)
    args = parser.parse_args()
    if (not os.environ.get("TENNIS_RUN_ID") or os.environ.get("GSIR_REQUIRE_COMPILED_PBR") != "1"
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0)):
        raise ValueError("The diagnosis requires the managed CUDA queue")
    args.output.mkdir(parents=True, exist_ok=False)
    measures = Measurements(args.output / "metrics.jsonl")
    try:
        measures.start()
        if not args.nht_only:
            request = read_json(args.request, "tennis_s1_request_v1")
            reference = read_json(args.probe, "tennis_s1_shadow_box_probe_v1")
            with measures.stage("capture_observation") as metric:
                metric.update(input_request_sha256=digest(args.request), input_probe_sha256=digest(args.probe))
                observe(request, reference, args.output, metric)
            torch.cuda.empty_cache()
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.pop("TORCH_EXTENSIONS_DIR", None)
        with measures.stage("nht_reference") as metric:
            subprocess.run(args.nht_reference_command, check=True, env=environment)
            receipt = read_json(args.output / "nht-receipt.json", "tennis_s1_nht_observation_v1")
            metric.update(nht_peak_rss_kib=receipt["host_peak_rss_kib"], output_bytes=receipt["output_bytes"])
    finally:
        measures.close()


if __name__ == "__main__":
    main()
