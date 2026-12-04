"""Attribute the frozen B00 court shadows to their opacity-crossing splats."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import numpy as np
import torch

from tennis_s1.__main__ import Measurements
from tennis_s1.fit import model_from_checkpoint, require_completed
from tennis_s1.inputs import digest, read_json
from tennis_s1.observe_blockers import coordinates_in_court, ground_coordinates
from tennis_s1.optics import caster_mask, field, light_coordinates, light_view, lite_depth, weather_box_mask
from tennis_s1.relight import read_receiver_plan, receiver_domain, sun_samples
from tennis_s1.shadow_probe import distribution, in_unobstructed_interior, net_profiles


NO_SHADOW, TALL, PERIMETER, NET_POST, SELF_SHADOW, FLOATING = range(6)
CLASS_NAMES = ("open", "tall", "perimeter", "net_post", "self_shadow", "floating")


def caster_classes(xyz, plan):
    """Apply the height, perimeter distance and net/post distance rules in metres."""
    x, y, z = xyz.unbind(-1)
    half = xyz.new_tensor(plan["playable_half_extent_m"])
    perimeter_distance = (xyz[:, :2].abs() - half).clamp_min(0).norm(dim=-1)
    post_distance_x = (x.abs() - plan["net"]["post_x_m"]).clamp_min(0)
    net_distance = torch.stack((post_distance_x, y), dim=1).norm(dim=-1)
    classes = torch.where(z < 0.3, SELF_SHADOW, FLOATING).to(torch.uint8)
    classes[perimeter_distance > 0.5] = PERIMETER
    classes[net_distance <= 0.3] = NET_POST
    classes[z >= 5.0] = TALL
    return classes


def traced_map(ray, domain, casters, box_ids, size, padding):
    keep = caster_mask(ray, domain, casters[0], casters[2], size, padding)
    subset = tuple(v[keep] for v in casters)
    view, projection, half = light_view(ray, domain, subset, padding)
    source_ids = torch.full((size, size), -1, dtype=torch.int32, device=ray.device)
    depth = lite_depth(subset, view, projection, size, half.tolist(), 0.0,
                       orthographic=True, blocker_indices=source_ids)
    if not torch.equal(depth > 0, source_ids >= 0):
        raise ValueError("The shadow depth and exact caster IDs disagree")
    lookup = torch.cat((box_ids.new_full((1,), -1), box_ids[keep]))
    return (view, projection, depth), lookup[source_ids.long() + 1]


def projected_hit(points, image, ids, bias):
    texel, coverage, receiver_depth = light_coordinates(points, image)
    size = image[2].shape[0]
    x, y = texel.floor().long().clamp(0, size - 1).unbind(-1)
    first_depth = image[2][y, x]
    blocks = coverage & (first_depth > 0) & (receiver_depth - bias > first_depth)
    return torch.where(blocks, ids[y, x], -1), coverage


def trace_disk(points, centre_map, centre_ids, maps, map_ids, rays, strengths, axis, bias):
    centre_hits, _ = projected_hit(points, centre_map, centre_ids, bias)
    hits = []
    summed = torch.zeros_like(points[..., 0])
    covered = torch.ones_like(summed, dtype=torch.bool)
    for image, ids, weight in zip(maps, map_ids, strengths.unbind(), strict=True):
        hit, inside = projected_hit(points, image, ids, bias)
        hits.append(hit)
        summed += ((hit < 0) & inside) * weight
        covered &= inside
    chosen = centre_hits
    # Use the nearest blocking disk ray at the penumbra if the axis is open.
    for index in (rays @ axis).argsort(descending=True, stable=True).tolist():
        chosen = torch.where(chosen >= 0, chosen, hits[index])
    return summed / strengths.sum(), covered, chosen


def class_summary(class_map, hit_map, region, max_capture_weights):
    n = int(region.sum())
    stats = {}
    for code, label in enumerate(CLASS_NAMES):
        selected = region & (class_map == code)
        ids = hit_map[selected].unique()
        count = int(selected.sum())
        row = {"floor_points": count, "fraction_of_floor_roi": count / n}
        if code != NO_SHADOW:
            weights = max_capture_weights[ids]
            row.update(
                distinct_gaussians=len(ids), max_capture_contribution=distribution(weights),
                zero_capture_contribution=int((weights == 0).sum()),
            )
        stats[label] = row
    return stats


def summarize_post(profiles, nominal_x, tolerance):
    profile = next(row for row in profiles if row["net_x_m"] == -nominal_x)
    offsets = np.linspace(*profile["offset_range_m"], len(profile["visibility"]))
    masked = (np.asarray(profile["visibility"]) < 0.5) & np.asarray(profile["covered"])
    starts = np.flatnonzero(masked & ~np.r_[False, masked[:-1]])
    ends = np.flatnonzero(masked & ~np.r_[masked[1:], False])
    intervals = [[float(offsets[start]), float(offsets[end])] for start, end in zip(starts, ends, strict=True)]
    adjacent = [interval for interval in intervals if interval[0] <= tolerance and interval[1] > 0]
    segment = next((interval for interval in adjacent if interval[0] <= 0), adjacent[0] if adjacent else None)
    length = profile["expected_length_m"]
    terminal_error = None if segment is None else abs(segment[1] - length)
    return {
        "post_x_m": profile["net_x_m"], "direction_xy": profile["shadow_unit_xy"],
        "expected_length_m": length, "intervals_m": intervals, "adjacent_interval_m": segment,
        "absolute_terminal_error_m": terminal_error,
        "pass": (terminal_error is not None and terminal_error <= tolerance
                 and segment[1] < offsets[-1] and all(profile["covered"])),
    }


def check_crossing_fixture(device):
    xyz = torch.tensor([[0., 0., 2.], [0., 0., 2.]], device=device)
    opacity = xyz.new_tensor([[0.35], [0.4]])
    scale = xyz.new_full((2, 3), 0.025)
    rotation = xyz.new_tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]])
    view, projection = torch.eye(4, device=device), torch.eye(4, device=device)
    projection[2, 2] = 0.25
    indices = torch.full((33, 33), -1, dtype=torch.int32, device=device)
    depth = lite_depth((xyz, opacity, scale, rotation), view, projection, 33, (1., 1.), 0.,
                       orthographic=True, blocker_indices=indices)
    control = lite_depth((xyz, opacity, scale, rotation), view, projection, 33, (1., 1.), 0., orthographic=True)
    torch.testing.assert_close(depth, control, atol=0, rtol=0)
    if int(indices[16, 16]) != 1 or float(depth[16, 16]) != 2 or int(indices[0, 0]) != -1:
        raise ValueError("The coincident-depth opacity crossing did not identify the second splat")


@torch.no_grad()
def measure(request, original, observation_weights, output, metric):
    model, saved = model_from_checkpoint(request["geometry"])
    require_completed(saved, "geometry")
    if saved["iteration"] != 30000 or saved["geometry_sha256"] != original["geometry_sha256"]:
        raise ValueError("v2 requires the exact geometry from the frozen shadow diagnostic")
    del saved
    gaussians = field(model)
    xyz = gaussians[0]
    check_crossing_fixture(xyz.device)
    plan = read_receiver_plan(request["shadow"]["receiver_plan"])
    matrix = torch.as_tensor(plan["nht_from_reference_court"], dtype=torch.float64, device=xyz.device)
    coords = coordinates_in_court(xyz, matrix)
    classes = caster_classes(coords, plan)
    grid, xy, points = ground_coordinates(plan, matrix.float())
    settings = request["shadow"]
    domain, _ = receiver_domain(settings, gaussians, plan)
    box_ids = weather_box_mask(xyz, plan).nonzero().flatten()
    box_casters = tuple(values[box_ids] for values in gaussians)
    if len(box_ids) != original["gaussians_in_weather_box"] or len(observation_weights) != len(xyz):
        raise ValueError("The frozen caster box or Gaussian order differs")
    surface_bias = settings["bias_metres"] * request["config"]["scene_units_per_metre"]
    map_args = (domain, box_casters, box_ids, settings["resolution"], settings["padding_scene_units"])
    summaries, raw = {}, {}
    for key in original["lights"]:
        light = read_json(Path(request["lights"]) / f"{key}.json", "court_weather_sun_light_v1")
        world_sun = xyz.new_tensor(light["direction_to_sun_in_nht_scene"])
        court_sun = xyz.new_tensor(light["direction_to_sun_in_court"])
        rays, strengths = sun_samples(light, xyz.device)
        centre, ids = traced_map(world_sun, *map_args)
        maps, map_ids = zip(*(traced_map(ray, *map_args) for ray in rays), strict=True)
        vis, coverage, caster = trace_disk(points, centre, ids, maps, map_ids, rays, strengths, world_sun, surface_bias)
        region = in_unobstructed_interior(xy, plan, court_sun)
        dark = vis < 0.5
        if not coverage[region].all() or not (caster[region & dark] >= 0).all():
            raise ValueError(f"{key}: a shaded point could not be attributed to a caster")
        median = float(torch.quantile(vis[region], 0.5))
        high = float((vis[region] >= 0.9).float().mean())
        baseline = original["lights"][key]["weather_box"]["ground"]
        if (abs(median - baseline["visibility_interior"]["p50"]) > 1e-6
                or abs(high - baseline["fraction_interior_visibility_ge_0_9"]) > 1e-6):
            raise ValueError(f"{key}: the v2 instrumentation changed the original shadow map")
        caster = torch.where(dark & region, caster, -1)
        labels = torch.where(caster >= 0, classes[caster.clamp_min(0)], NO_SHADOW)
        rows = class_summary(labels, caster, region, observation_weights)
        false = rows["self_shadow"]["floor_points"] + rows["floating"]["floor_points"]
        n = int(region.sum())
        summaries[key] = {
            "floor_roi_points": n, "floor_visibility": distribution(vis[region]),
            "fraction_visibility_ge_0_9": high, "classes": rows, "false_shadow_points": false,
            "false_shadow_fraction": false / n, "real_shadow_fraction": float((region & dark).sum() - false) / n,
        }
        if key.startswith(("a090-", "a270-")):
            profiles = net_profiles(plan, matrix.float(), court_sun, maps, strengths, surface_bias)
            summaries[key]["net_post"] = summarize_post(
                profiles, plan["net"]["post_x_m"], plan["ground_alignment_q95_m"],
            )
        raw[f"{key}_id"] = caster.int().reshape(grid.shape[:2]).cpu().numpy()
        raw[f"{key}_class"] = labels.reshape(grid.shape[:2]).cpu().numpy()
        raw[f"{key}_roi"] = region.reshape(grid.shape[:2]).cpu().numpy()
        raw[f"{key}_visibility"] = vis.reshape(grid.shape[:2]).cpu().numpy()
    failed = [key for key, row in summaries.items() if row["false_shadow_fraction"] > 0.05]
    post_ok = all(row["net_post"]["pass"] for row in summaries.values() if "net_post" in row)
    decision = "passed"
    if failed:
        decision = "floor_self_shadow"
        if any(summaries[key]["classes"]["floating"]["floor_points"]
               >= summaries[key]["classes"]["self_shadow"]["floor_points"] for key in failed):
            decision = "floating_or_mixed"
    elif not post_ok:
        decision = "post_shadow_failed"
    evidence = {
        "schema": "tennis_s1_shadow_v2_v1", "geometry_step": 30000,
        "geometry_sha256": original["geometry_sha256"], "gaussians": len(xyz), "box_gaussians": len(box_ids),
        "false_shadow_limit": 0.05, "tested_baseline_bias_m": settings["bias_metres"],
        "decision": decision, "failed_lights": failed, "post_shadows_passed": post_ok,
        "lights": summaries,
    }
    np.savez_compressed(output / "samples.npz", court_grid_m=grid.cpu().numpy(), caster_centres_m=coords.cpu().numpy(),
                        caster_max_sigma_m=(gaussians[2].amax(dim=-1) / request["config"]["scene_units_per_metre"]).cpu().numpy(),
                        caster_opacity=gaussians[1][:, 0].cpu().numpy(), **raw)
    with (output / "v2.json").open("x") as f:
        json.dump(evidence, f, indent=2, allow_nan=False)
    metric.update(
        decision=decision, gaussians=len(xyz), box_gaussians=len(box_ids),
        output_bytes=sum(p.stat().st_size for p in output.iterdir() if p.is_file()),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--observation-arrays", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (not os.environ.get("TENNIS_RUN_ID") or os.environ.get("GSIR_REQUIRE_COMPILED_PBR") != "1"
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0)):
        raise RuntimeError("Use the managed CUDA queue")
    args.output.mkdir(parents=True, exist_ok=False)
    request = read_json(args.request, "tennis_s1_request_v1")
    original = read_json(args.probe, "tennis_s1_shadow_box_probe_v1")
    with np.load(args.observation_arrays, allow_pickle=False) as inputs:
        weights = torch.from_numpy(inputs["scene_max_weights"])
    measures = Measurements(args.output / "metrics.jsonl")
    try:
        measures.start()
        with measures.stage("shadow_v2") as metric:
            metric.update(input_request_sha256=digest(args.request), input_probe_sha256=digest(args.probe),
                          input_observation_sha256=digest(args.observation_arrays))
            measure(request, original, weights.cuda(), args.output, metric)
    finally:
        measures.close()


if __name__ == "__main__":
    main()
