"""Compare camera and court-plane receivers with and without the caster box."""

import json
from pathlib import Path

import torch

from arguments import PipelineParams
from tennis_s1.fit import gbuffer, model_from_checkpoint, require_completed, upstream_parameters
from tennis_s1.inputs import read_json, safe_id, synthetic_cameras
from tennis_s1.optics import column_casters, field, light_coordinates, shadow_map, visible, weather_box_mask
from tennis_s1.relight import read_receiver_plan, receiver_domain, sun_samples


def distribution(values):
    if not values.numel():
        return None
    values = values.flatten().float()
    quantiles = torch.quantile(values, values.new_tensor([0.01, 0.1, 0.5, 0.9, 0.99])).tolist()
    return {
        **dict(zip(("p01", "p10", "p50", "p90", "p99"), quantiles, strict=True)),
        "min": float(values.min()), "max": float(values.max()), "count": values.numel(),
    }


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


def matching_blockers(depths, center, casters):
    """Resolve threshold-crossing centre depths where their float matches are unique."""
    w2c = center[0]
    z = casters[0] @ w2c[2, :3] + w2c[2, 3]
    sorted_z, order = z.sort()
    # The CUDA rasterizer accumulates the dot product in float32 with FMA.
    roundoff = torch.finfo(depths.dtype).eps * (depths.abs() + w2c[2, 3].abs()) * 8
    start = torch.searchsorted(sorted_z, depths - roundoff)
    stop = torch.searchsorted(sorted_z, depths + roundoff, right=True)
    matched = stop - start == 1
    return order[start[matched]], int((stop == start).sum()), int((stop - start > 1).sum())


def blocker_stats(center, center_casters, matrix, scale, depths, plan):
    indices, unmatched, ambiguous = matching_blockers(depths, center, center_casters)
    result = {"shadow_probes": len(depths), "unmatched": unmatched, "ambiguous": ambiguous,
              "matched": len(indices), "distinct_gaussians": len(indices.unique())}
    if len(indices):
        xyz, opacity, sigma, _ = center_casters
        points = xyz[indices]
        metric = project(points, torch.linalg.inv(matrix))
        result.update(
            position_x_m=distribution(metric[:, 0]), position_y_m=distribution(metric[:, 1]),
            height_m=distribution(metric[:, 2]), sigma_max_m=distribution(sigma[indices].amax(-1) / scale),
            opacity=distribution(opacity[indices]),
            matched_outside_weather_box=int((~weather_box_mask(points, plan)).sum()),
        )
    return result


def ground_probes(plan, matrix, sun, maps, weights, center, center_casters, bias, scale):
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
        "fraction_interior_visibility_ge_0_9": float((fraction[clear] >= 0.9).float().mean()),
        "coverage_interior": float(covered[clear].float().mean()),
        "center_blocker_distance_above_ground_m": distribution((z[margin] - blocker[margin]) / scale),
        "projected_court_span_texels_xy": (uv.amax(0) - uv.amin(0)).tolist(),
        "unique_center_texels_sampled": len((u[inside] + size * v[inside]).unique()),
        "reference_ground_sample_count": len(points),
        "center_shadow_blockers": blocker_stats(
            center, center_casters, matrix, scale, blocker[margin & (z - bias > blocker)], plan,
        ),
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
    if request["config"]["mode"] == "production":
        if saved["contract"]["config"] != request["config"]:
            raise ValueError("The production shadow probe requires geometry from the same configuration")
        require_completed(saved, "geometry")
    xyz, opacity, scale, _ = gaussians = field(model)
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
    receivers, _ = receiver_domain(shadow, gaussians, plan)
    inside = weather_box_mask(xyz, plan)
    inside_casters = tuple(values[inside] for values in gaussians)

    results = {}
    for name, view_data in by_light.items():
        light = read_json(Path(request["lights"]) / f"{safe_id(name)}.json", "court_weather_sun_light_v1")
        rays, weights = sun_samples(light, xyz.device)
        axis = xyz.new_tensor(light["direction_to_sun_in_nht_scene"])
        metric_sun = xyz.new_tensor(light["direction_to_sun_in_court"])
        conditions = {}
        for variant, casters in (("unbounded", gaussians), ("weather_box", inside_casters)):
            size, padding = (shadow[name] for name in ("resolution", "padding_scene_units"))
            settings = (receivers, casters, size, padding)
            # Both arms share the scene, footprint and directional cull.
            center_casters = column_casters(axis, *settings)
            center_stats = {}
            center = shadow_map(axis, receivers, center_casters, size, padding, stats=center_stats)
            maps = [shadow_map(ray, *settings, crop_casters=True) for ray in rays]
            center_stats["metres_per_texel_xy"] = [p / scale_m for p in center_stats["pitch_scene_units"]]
            conditions[variant] = {
                "center_map": center_stats,
                "ground": ground_probes(plan, matrix, metric_sun, maps, weights, center, center_casters, bias, scale_m),
                "views": camera_probes(view_data, plan, matrix, metric_sun, maps, weights, bias),
                "net_profiles": net_profiles(plan, matrix, metric_sun, maps, weights, bias),
            }
        results[name] = conditions
    payload = {
        "schema": "tennis_s1_shadow_box_probe_v1", "geometry_step": saved["iteration"],
        "geometry_sha256": saved["geometry_sha256"], "gaussians": len(xyz),
        "gaussians_in_weather_box": int(inside.sum()),
        "gaussian_max_scale_m": distribution(scale.amax(1) / scale_m),
        "opacity": distribution(opacity), "ground_plan_sha256": shadow["receiver_plan"]["sha256"],
        "lights": results,
    }
    Path(request["output"]).parent.mkdir(parents=True, exist_ok=True)
    with Path(request["output"]).open("x") as file:
        json.dump(payload, file, allow_nan=False)
    return {"gaussians": len(xyz), "geometry_step": saved["iteration"], "light_count": len(results)}
