"""Compare camera and survey-plane receivers using two shadow-map bounds."""

import json
from pathlib import Path

import torch

from arguments import PipelineParams
from tennis_s1.fit import gbuffer, model_from_checkpoint, upstream_parameters
from tennis_s1.inputs import read_json, safe_id, synthetic_cameras
from tennis_s1.optics import field, light_coordinates, shadow_map, visible
from tennis_s1.relight import read_receiver_plan, receiver_domain, sun_samples


def distribution(values):
    if not values.numel():
        return None
    p01, p50, p99 = torch.quantile(values.flatten().float(), values.new_tensor([0.01, 0.5, 0.99]).float()).tolist()
    return {"p01": p01, "p50": p50, "p99": p99, "count": values.numel()}


def project(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def in_unobstructed_interior(xy, plan, sun):
    # Use the central playing court to avoid the perimeter fence and benches.
    # Leave the net, its projected shadow and the alignment error outside the sample.
    in_play = (xy.abs() < xy.new_tensor(plan["playable_half_extent_m"]) - 1.0).all(-1)
    band = abs(sun[1] / sun[2]) * plan["net"]["post_height_m"] + plan["ground_alignment_q95_m"]
    return in_play & (xy[..., 1].abs() > band)


def disk_visibility(points, maps, strengths, bias):
    summed = torch.zeros_like(points[..., 0])
    covered = torch.ones_like(summed, dtype=torch.bool)
    for depth, weight in zip(maps, strengths.unbind(), strict=True):
        open_sun, inside = visible(points, depth, bias)
        summed += (open_sun & inside) * weight
        covered &= inside
    return summed / strengths.sum(), covered


def ground_probes(plan, matrix, sun, maps, weights, center, bias, scale):
    extent = matrix.new_tensor(plan["playable_half_extent_m"])
    axes = [torch.linspace(-n, n, int(2 * n / 0.035) + 1, device=matrix.device) for n in extent.tolist()]
    xy = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 1)
    points = project(torch.cat((xy, torch.zeros_like(xy[:, :1])), -1), matrix)
    fraction, covered = disk_visibility(points, maps, weights, bias)
    clear = in_unobstructed_interior(xy, plan, sun)
    uv, inside, z = light_coordinates(points, center)
    size = center[2].shape[0]
    u, v = uv.floor().long().clamp(0, size - 1).unbind(-1)
    blocker = center[2][v, u]
    margin = inside & clear & (blocker > 0)
    return {
        "visibility_interior": distribution(fraction[clear]),
        "coverage_interior": float(covered[clear].float().mean()),
        "center_blocker_distance_above_ground_m": distribution((z[margin] - blocker[margin]) / scale),
        "projected_court_span_texels_xy": (uv.amax(0) - uv.amin(0)).tolist(),
        "unique_center_texels_sampled": len((u[inside] + size * v[inside]).unique()),
        "reference_ground_sample_count": len(points),
    }


def net_profiles(plan, matrix, sun, maps, strengths, bias):
    horizontal = sun[:2].norm()
    shadow = -sun[:2] / horizontal
    profiles = []
    for x, height in plan["net"]["profile"]:
        length = float(height * horizontal / sun[2])
        distance = torch.linspace(-0.6, length + 0.6, 161, device=matrix.device)
        xy = distance[:, None] * shadow + matrix.new_tensor([x, 0.0])
        points = project(torch.cat((xy, torch.zeros_like(xy[:, :1])), -1), matrix)
        fraction, covered = disk_visibility(points, maps, strengths, bias)
        profiles.append({
            "net_x_m": x, "expected_length_m": length, "shadow_unit_xy": shadow.tolist(),
            "offset_range_m": [float(distance[0]), float(distance[-1])],
            "visibility": fraction.tolist(), "covered": covered.tolist(),
        })
    return profiles


def camera_probes(cameras, plan, matrix, sun, maps, weights, bias):
    inverse = torch.linalg.inv(matrix)
    metrics = {}
    for key, (camera, points, supported) in cameras.items():
        origin = project(camera.camera_center, inverse)
        rays = camera.pinhole_rays() @ inverse[:3, :3].T
        distance = -origin[2] / rays[..., 2]
        ideal = origin + rays * distance[..., None]
        ground = (distance >= camera.znear) & in_unobstructed_interior(ideal[..., :2], plan, sun)
        chosen = supported & ground
        if not ground.any():
            metrics[key] = {"court_pixels": 0}
            continue
        xyz = points[chosen]
        actual = project(xyz, inverse)
        error = (actual - ideal[chosen]).norm(dim=-1)
        on_ground = error <= plan["ground_alignment_q95_m"]
        fractions, coverage = disk_visibility(xyz, maps, weights, bias)
        metrics[key] = {
            "court_pixels": int(ground.sum()), "supported_court_pixels": len(xyz),
            "near_ground_pixels": int(on_ground.sum()), "height_m": distribution(actual[:, 2]),
            "error_from_ground_receiver_m": distribution(error),
            "visibility_all_supported_court": distribution(fractions),
            "visibility_near_ground": distribution(fractions[on_ground]),
            "covered_court_pixels": int(coverage.sum()),
        }
    return metrics


@torch.no_grad()
def probe(request):
    model, saved = model_from_checkpoint(request["geometry"])
    xyz, opacity, scale, rotation = gaussians = field(model)
    shadow = request["shadow"]
    plan = read_receiver_plan(shadow["receiver_plan"])
    matrix = xyz.new_tensor(plan["nht_from_reference_court"])
    scale_m = request["config"]["scene_units_per_metre"]
    bias = shadow["bias_metres"] * scale_m
    cameras = synthetic_cameras(Path(request["config"]["scene"]), request["split"])
    pipe = upstream_parameters(PipelineParams)
    black = xyz.new_zeros(3)
    by_light = {}
    for row in request["views"]:
        key = safe_id(row["base_sample_id"])
        camera = cameras[key].camera(None)
        g = gbuffer(camera, model, pipe, black)
        by_light.setdefault(row["light_id"], {})[key] = (camera, g[1], g[4][..., 0])
    for light_id in request["net_probe_lights"]:
        by_light.setdefault(light_id, {})

    results = {}
    for name, view_data in by_light.items():
        light = read_json(Path(request["lights"]) / f"{safe_id(name)}.json", "court_weather_sun_light_v1")
        rays, weights = sun_samples(light, xyz.device)
        axis = xyz.new_tensor(light["direction_to_sun_in_nht_scene"])
        metric_sun = xyz.new_tensor(light["direction_to_sun_in_court"])
        conditions = {}
        for variant in ("all_gaussians", "court_ground_column"):
            adjusted = shadow if variant == "court_ground_column" else {"receiver_bounds": "all_gaussian_centers"}
            receivers, crop = receiver_domain(adjusted, gaussians)
            settings = (receivers, gaussians, shadow["resolution"], shadow["padding_scene_units"])
            center_stats = {}
            center = shadow_map(axis, *settings, crop_casters=crop, stats=center_stats)
            maps = [shadow_map(ray, *settings, crop_casters=crop) for ray in rays]
            center_stats["metres_per_texel_xy"] = [p / scale_m for p in center_stats["pitch_scene_units"]]
            conditions[variant] = {
                "center_map": center_stats,
                "ground": ground_probes(plan, matrix, metric_sun, maps, weights, center, bias, scale_m),
                "views": camera_probes(view_data, plan, matrix, metric_sun, maps, weights, bias),
                "net_profiles": net_profiles(plan, matrix, metric_sun, maps, weights, bias),
            }
        results[name] = conditions
    payload = {
        "schema": "tennis_s1_shadow_probe_v1", "geometry_step": saved["iteration"],
        "geometry_sha256": saved["geometry_sha256"], "gaussians": len(xyz),
        "gaussian_max_scale_m": distribution(scale.amax(1) / scale_m),
        "opacity": distribution(opacity), "ground_plan_sha256": shadow["receiver_plan"]["sha256"],
        "lights": results,
    }
    Path(request["output"]).parent.mkdir(parents=True, exist_ok=True)
    with Path(request["output"]).open("x") as file:
        json.dump(payload, file, allow_nan=False)
    return {"gaussians": len(xyz), "geometry_step": saved["iteration"], "light_count": len(results)}
