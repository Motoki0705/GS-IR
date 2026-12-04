"""Directional shadow maps and linear GS-IR re-rendering."""

from collections import defaultdict
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F

from arguments import PipelineParams
from gaussian_renderer import render
from pbr import CubemapLight, get_brdf_lut, pbr_shading
from pbr.light import cube_to_dir
from pbr.renderutils.bsdf import bsdf_pbr_specular

from tennis_s1.bake import ambient_visibility, load_volume
from tennis_s1.fit import fitted_shading, gbuffer, lighting_modules, model_from_checkpoint, require_completed, upstream_parameters
from tennis_s1.inputs import digest, read_json, safe_id, synthetic_cameras
from tennis_s1.optics import field, receiver_corners, shadow_map, visible, weather_box_mask, with_floor_depth_bias
from tennis_s1.timing import Timings


def linear_sky(dirs, sky):
    axis = dirs.new_tensor(sky["axis_in_nht_scene"])
    scale = sky["scale"]
    up = (dirs @ axis).clamp(-1, 1)
    value = torch.where(up >= 0, scale * (1 + up), 0)
    return value[..., None].expand_as(dirs)


def sky_light(sky, pixels):
    light = CubemapLight(base_res=pixels).cuda().eval()
    a = (torch.arange(pixels, device="cuda") + 0.5) * (2 / pixels) - 1
    y, x = torch.meshgrid(a, a, indexing="ij")
    sample_dirs = F.normalize(torch.stack([cube_to_dir(i, x, y) for i in range(6)]), dim=-1)
    light.base.copy_(linear_sky(sample_dirs, sky))
    light.build_mips()
    return light


def sun_samples(light, device):
    axis = torch.as_tensor(light["direction_to_sun_in_nht_scene"], device=device)
    samples = light["disk_samples"]
    directions = torch.tensor(samples["directions_in_nht_scene"], dtype=torch.float32, device=device)
    weights = torch.tensor(samples["weights_sr"], dtype=torch.float32, device=device)
    sun_radiance = light["sun_radiance"]
    if (
        weights.shape not in ((8,), (16,), (32,)) or directions.shape != (len(weights), 3)
        or not torch.isfinite(directions).all() or not torch.isfinite(weights).all()
        or not (weights > 0).all() or not math.isfinite(sun_radiance) or sun_radiance <= 0
        or not torch.allclose(directions.norm(dim=-1), torch.ones_like(weights), atol=1e-6, rtol=0)
        or not torch.isclose(weights.sum(), weights.new_tensor(light["sun_disk_solid_angle_sr"]), rtol=1e-5, atol=0)
        or not torch.isclose(torch.dot(directions @ axis, weights) * sun_radiance,
                             weights.new_tensor(light["direct_irradiance_at_normal_incidence"]),
                             rtol=2e-5, atol=0)
    ):
        raise ValueError("Invalid shared sun disk")
    return directions, weights * sun_radiance


def read_receiver_plan(reference):
    if digest(reference["path"]) != reference["sha256"]:
        raise ValueError("Shadow receiver plan hash mismatch")
    return read_json(reference["path"], "tennis_s1_shadow_receivers_v1")


def receiver_domain(shadow, gaussians, plan=None):
    xyz = gaussians[0]
    if "receiver_plan" in shadow:
        if plan is None:
            plan = read_receiver_plan(shadow["receiver_plan"])
        points = xyz.new_tensor(plan["receivers_nht"])
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 8 or not torch.isfinite(points).all():
            raise ValueError("Invalid ground receiver footprint")
        return points, True
    bounds = shadow["receiver_bounds"]
    if bounds == "all_gaussian_centers":
        bounds = torch.stack((xyz.amin(0), xyz.amax(0)))
    return receiver_corners(bounds, xyz.device), False


def light_groups(views):
    groups = defaultdict(list)
    for row in views:
        key = safe_id(row["base_sample_id"])
        light = safe_id(row["light_id"])
        groups[light.rsplit("-i", 1)[0]].append((key, light))
    return groups


def edited_shading(G, volume, sky, sky_definition, directions, strengths, shadow_maps, bias, brdf_lut):
    normals, points, view, alpha, support, albedo, roughness, metal = G
    occlusion, in_volume = ambient_visibility(volume, points, normals, support)
    sky_surface = pbr_shading(
        sky, normals, view, albedo, roughness, support, metallic=metal, occlusion=occlusion,
        irradiance=torch.zeros_like(albedo), brdf_lut=brdf_lut, linear_output=True,
    )["render_rgb"]
    sky_image = sky_surface * alpha + linear_sky(-view, sky_definition) * (1 - alpha * support)
    direct = torch.zeros_like(sky_surface)
    covered = support[..., 0].clone()
    visible_weight = torch.zeros_like(points[..., 0])
    f0 = albedo * metal + 0.04 * (1 - metal)
    diffuse = albedo * (1 - metal) / math.pi
    for ray, strength, depth in zip(directions, strengths.unbind(), shadow_maps, strict=True):
        ray = ray.expand_as(points)
        cosine = (normals * ray).sum(-1, keepdim=True).clamp_min(0)
        unshadowed, inside = visible(points, depth, bias)
        covered &= inside
        # Outside-map receivers receive only sky, and the coverage image retains them for QA.
        cast = (unshadowed & inside & support[..., 0])
        highlight = bsdf_pbr_specular(f0, normals, view, ray, roughness.square(), min_roughness=0.04)
        direct += (diffuse * cosine + highlight) * (strength * cast[..., None])
        visible_weight += strength * cast
    return {
        "linear": sky_image + direct * alpha,
        "sky_only": sky_image,
        "direct": direct * alpha,
        "albedo": albedo,
        "shadow_visibility": visible_weight / strengths.sum(),
        "shadow_coverage": covered,
        "bake_coverage": in_volume,
        "support": support[..., 0],
    }


def save_image_arrays(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        staging = Path(file.name)
        try:
            np.savez(file, **{key: value.detach().cpu().numpy() for key, value in arrays.items()})
            file.flush()
            os.fsync(file.fileno())
            os.link(staging, path)
        finally:
            staging.unlink(missing_ok=True)


@torch.no_grad()
def relight(request, fixture=None):
    cfg = request["config"]
    model, saved = model_from_checkpoint(request["material"])
    require_completed(saved, "material")
    if saved["contract"]["config"] != cfg or saved["contract"]["bake_sha256"] != request["bake"]["sha256"]:
        raise ValueError("Relighting configuration differs from material fitting")
    volume = load_volume(request["bake"], saved["geometry_sha256"])
    learned, irradiance = lighting_modules(cfg["lighting"])
    learned.load_state_dict(saved["cubemap"], strict=True)
    irradiance.load_state_dict(saved["irradiance"], strict=True)
    learned.build_mips()
    brdf_lut = get_brdf_lut().cuda()
    pipe = upstream_parameters(PipelineParams)
    black = torch.zeros(3, device="cuda")
    gaussians = field(model)
    shadow = request["shadow"]
    plan = read_receiver_plan(shadow["receiver_plan"]) if "receiver_plan" in shadow else None
    receivers, crop = receiver_domain(shadow, gaussians, plan)
    casters = gaussians
    if plan is not None and "weather_box" in plan:
        keep = weather_box_mask(gaussians[0], plan)
        casters = tuple(values[keep] for values in gaussians)
    bias = shadow["bias_metres"] * cfg["scene_units_per_metre"]
    if not math.isfinite(bias) or bias <= 0:
        raise ValueError("Positive cast-shadow bias required")
    depth_bias_texels = shadow.get("depth_bias_texels", 0)
    if depth_bias_texels:
        if plan is None:
            raise ValueError("Texel depth bias requires the aligned floor plane")
        floor_normal = gaussians[0].new_tensor(plan["nht_from_reference_court"])[:3, 2]
    scene = Path(cfg["scene"])
    cameras = fixture if fixture is not None else synthetic_cameras(scene, request["split"])
    groups = light_groups(request["views"])
    light_root = Path(request["lights"])
    sky, sky_definition = None, None
    output = Path(request["output"])
    completed = []
    timing = Timings(cfg["mode"] == "benchmark")
    cache_builds = {}
    for group in groups.values():
        first_dirs, maps = None, None
        for key, light_id in group:
            light = read_json(light_root / f"{light_id}.json", "court_weather_sun_light_v1")
            if sky is None:
                sky_definition = light["sky"]
                sky = sky_light(sky_definition, cfg["lighting"]["render_cubemap_px"])
            if light["sky"] != sky_definition:
                raise ValueError("The sky must be fixed across a relighting batch")
            dirs, strengths = sun_samples(light, black.device)
            if maps is None:
                first_dirs = dirs
                start = timing.start()
                maps = [
                    shadow_map(ray, receivers, casters, shadow["resolution"], shadow["padding_scene_units"],
                               crop_casters=crop)
                    for ray in dirs
                ]
                if depth_bias_texels:
                    maps = [with_floor_depth_bias(image, floor_normal, depth_bias_texels) for image in maps]
                group_id = light_id.rsplit("-i", 1)[0]
                cache_builds[group_id] = cache_builds.get(group_id, 0) + 1
                timing.stop(start, "maps_per_disk" if completed else "maps_first_disk", len(casters[0]))
            if not dirs.equal(first_dirs):
                raise ValueError("Shadow maps cannot be reused for different ray directions")
            start = timing.start()
            camera = cameras[key].camera(cfg["long_side"])
            G = gbuffer(camera, model, pipe, black)
            arrays = edited_shading(G, volume, sky, sky_definition, dirs, strengths, maps, bias, brdf_lut)
            if request["qa"]:
                arrays["no_edit_pbr"] = fitted_shading(G, volume, learned, irradiance, brdf_lut)
                arrays["no_edit_sh_srgb"] = render(camera, model, pipe, black)["render"].permute(1, 2, 0).clamp(0, 1)
                arrays["points_nht"] = G[1]
            for name in ("linear", "sky_only", "direct"):
                if not torch.isfinite(arrays[name]).all():
                    raise ValueError(f"{key}/{light_id}: non-finite {name}")
            coverage = arrays["shadow_coverage"]
            supported = arrays["support"]
            if not supported.any() or not coverage.any():
                raise ValueError(f"{key}/{light_id}: no shared camera and shadow-map support")
            name = f"{key}--{light_id}.npz"
            save_image_arrays(output / name, arrays if request["qa"] else {"linear": arrays["linear"]})
            kind = "qa_view" if request["qa"] else "edited_view"
            timing.stop(start, kind if completed else "first_view", len(gaussians[0]))
            completed.append({
                "base_sample_id": key, "light_id": light_id, "output": name,
                "supported_px": int(supported.sum()), "shadow_covered_px": int(coverage.sum()),
                "bake_covered_px": int(arrays["bake_coverage"].sum()),
            })
    return {"gaussians": len(model.get_xyz), "completed": completed,
            "casters_before_direction_cull": len(casters[0]), "cache_builds": cache_builds,
            "render_wall_times": timing.summary()}
