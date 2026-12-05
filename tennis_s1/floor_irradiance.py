"""Evaluate the fitted and edited diffuse irradiance at frozen floor receivers."""

import math
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch
from gs_ir import _C as gs_ir_ext

from baking import get_envmap_dirs
from utils.sh_utils import components_from_spherical_harmonics
from tennis_s1.bake import DEGREE, load_volume
from tennis_s1.fit import lighting_modules, model_from_checkpoint, require_completed
from tennis_s1.inputs import digest, read_json
from tennis_s1.observe_blockers import coordinates_in_court
from tennis_s1.optics import field, shadow_map, visible, weather_box_mask, with_floor_depth_bias
from tennis_s1.relight import light_groups, linear_sky, read_receiver_plan, receiver_domain, save_image_arrays, sun_samples
from tennis_s1.shadow_v2 import NET_POST, PERIMETER, TALL, caster_classes, trace_disk, traced_map


def floor_shadow_casters(xyz, court, scope):
    """Restrict direct-light casters while retaining the v2 class for attribution."""
    keep = weather_box_mask(xyz, court)
    if scope == "weather_box":
        return keep, None
    if scope != "v2_real":
        raise ValueError(f"Unknown floor shadow caster scope: {scope}")
    transform = torch.as_tensor(court["nht_from_reference_court"], dtype=torch.float64, device=xyz.device)
    categories = caster_classes(coordinates_in_court(xyz, transform), court)
    return keep & ((categories == TALL) | (categories == PERIMETER) | (categories == NET_POST)), categories


def irradiance_basis(directions, solid_angles, normal):
    """Project the cosine-weighted radiance integral into the baked SH basis."""
    cosine = (directions @ normal).clamp_min(0)[..., None]
    weighted = components_from_spherical_harmonics(DEGREE, directions) * solid_angles * cosine
    return weighted.reshape(-1, DEGREE**2)


def ambient_coefficients(volume, points, normal):
    bound = volume["config"]["bound"]
    covered = (points.abs() <= bound).all(-1)
    coefficients = points.new_zeros((len(points), DEGREE**2))
    if covered.any():
        selected = points[covered].contiguous()
        # Match the native visibility interpolation at the exact floor point.
        interpolated, _ = gs_ir_ext.sparse_interpolate_coefficients(
            volume["coefficients"], volume["occlusion_ids"],
            points.new_tensor([-bound] * 3 + [bound] * 3),
            selected, normal.expand_as(selected).contiguous(), DEGREE,
        )
        coefficients[covered] = interpolated[..., 0]
    return coefficients, covered


def direct_irradiance(points, normal, directions, strengths, maps, bias):
    energy = points.new_zeros(len(points))
    visible_weight = torch.zeros_like(energy)
    covered = torch.ones_like(energy, dtype=torch.bool)
    cosines = (directions @ normal).clamp_min(0)
    for cosine, strength, image in zip(cosines.unbind(), strengths.unbind(), maps, strict=True):
        unshadowed, inside = visible(points, image, bias)
        covered &= inside
        transmitted = (unshadowed & inside) * strength
        energy += transmitted * cosine
        visible_weight += transmitted
    return energy, visible_weight / strengths.sum(), covered


@torch.no_grad()
def evaluate_floor_irradiance(request):
    cfg = request["config"]
    model, saved = model_from_checkpoint(request["material"])
    require_completed(saved, "material")
    if saved["contract"]["config"] != cfg or saved["contract"]["bake_sha256"] != request["bake"]["sha256"]:
        raise ValueError("Floor irradiance must use the completed material fit and its AO volume")
    volume = load_volume(request["bake"], saved["geometry_sha256"])
    learned, _ = lighting_modules(cfg["lighting"])
    learned.load_state_dict(saved["cubemap"], strict=True)
    gaussians = field(model)
    shadow = request["shadow"]
    if shadow["depth_bias_texels"] != 2:
        raise ValueError("Expected the approved 2-texel floor correction")
    plan = read_receiver_plan(shadow["receiver_plan"])
    receivers, crop = receiver_domain(shadow, gaussians, plan)
    scope = request.get("floor_shadow_casters", "weather_box")
    keep, categories = floor_shadow_casters(gaussians[0], plan, scope)
    track_casters = scope == "v2_real" and request["split"] == "calibration"
    if track_casters and not crop:
        raise ValueError("Calibration caster attribution requires the shared receiver crop")
    casters = tuple(values[keep] for values in gaussians)
    bias = shadow["bias_metres"] * cfg["scene_units_per_metre"]
    if not math.isfinite(bias) or bias <= 0:
        raise ValueError("Positive cast-shadow bias required")
    floor_normal = gaussians[0].new_tensor(plan["nht_from_reference_court"])[:3, 2]
    normal = floor_normal / floor_normal.norm()
    height = volume["config"]["sh_height"]
    solid_angles, environment_dirs = get_envmap_dirs([height, 2 * height])
    basis = irradiance_basis(environment_dirs, solid_angles, normal)
    capture = dr.texture(
        learned.base[None].contiguous(), environment_dirs[None].contiguous(), filter_mode="linear", boundary_mode="cube",
    )
    capture_basis = basis.T @ capture.reshape(-1, 3)
    sky_basis, sky_definition = None, None
    output = Path(request["output"])
    light_root = Path(request["lights"])
    completed, cache_builds = [], {}
    for group in light_groups(request["views"]).values():
        first_dirs, maps = None, None
        for key, light_id in group:
            light = read_json(light_root / f"{light_id}.json", "court_weather_sun_light_v1")
            if sky_basis is None:
                sky_definition = light["sky"]
                sky_basis = basis.T @ linear_sky(environment_dirs, sky_definition).reshape(-1, 3)
            if light["sky"] != sky_definition:
                raise ValueError("The sky must be fixed across a floor irradiance batch")
            directions, strengths = sun_samples(light, normal.device)
            if maps is None:
                first_dirs = directions
                if track_casters:
                    axis = normal.new_tensor(light["direction_to_sun_in_nht_scene"])
                    args = (receivers, casters, keep.nonzero().flatten(),
                            shadow["resolution"], shadow["padding_scene_units"])
                    centre, centre_ids = traced_map(axis, *args)
                    centre = with_floor_depth_bias(centre, floor_normal, shadow["depth_bias_texels"])
                    traced, map_ids = zip(*(traced_map(ray, *args) for ray in directions), strict=True)
                    maps = [with_floor_depth_bias(image, floor_normal, shadow["depth_bias_texels"])
                            for image in traced]
                    del traced
                else:
                    maps = [
                        with_floor_depth_bias(shadow_map(
                            ray, receivers, casters, shadow["resolution"], shadow["padding_scene_units"],
                            crop_casters=crop,
                        ), floor_normal, shadow["depth_bias_texels"])
                        for ray in directions
                    ]
                cache_builds[light_id.rsplit("-i", 1)[0]] = len(maps)
            if not directions.equal(first_dirs):
                raise ValueError("Shadow maps cannot be reused for different ray directions")
            ref = request["floor_receivers"][key]
            if digest(ref["path"]) != ref["sha256"]:
                raise ValueError(f"{key}: floor receiver hash mismatch")
            with np.load(ref["path"], allow_pickle=False) as source:
                xyz = source["points_nht"]
            if xyz.dtype != np.float32 or xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
                raise ValueError(f"{key}: expected finite NHT-space floor points")
            points = torch.from_numpy(xyz).to(normal.device)
            coeff, ambient_coverage = ambient_coefficients(volume, points, normal)
            capture = coeff @ capture_basis
            sky = coeff @ sky_basis
            direct, sun_visibility, shadow_coverage = direct_irradiance(points, normal, directions, strengths, maps, bias)
            if not (torch.isfinite(capture).all() and torch.isfinite(sky).all() and torch.isfinite(direct).all()):
                raise ValueError(f"{key}: non-finite irradiance")
            # A truncated visibility expansion can give negative integrals. Record
            # them before enforcing the physical nonnegative irradiance range.
            name = f"{key}--{light_id}.npz"
            arrays = {
                "capture": capture.clamp_min(0), "relit": sky.clamp_min(0) + direct[:, None],
                "shadow_visibility": sun_visibility, "shadow_coverage": shadow_coverage,
                "ambient_coverage": ambient_coverage,
            }
            if track_casters:
                visibility, covered, hit = trace_disk(
                    points, centre, centre_ids, maps, map_ids, directions, strengths, axis, bias,
                )
                torch.testing.assert_close(visibility, sun_visibility, atol=0, rtol=0)
                shaded = covered & (visibility < 0.5)
                if not torch.equal(covered, shadow_coverage) or not (hit[shaded] >= 0).all():
                    raise ValueError("Filtered calibration shadow could not be attributed")
                arrays["shadow_caster"] = torch.where(shaded, hit, -1)
                arrays["shadow_caster_class"] = torch.where(shaded, categories[hit.clamp_min(0)], 0)
            save_image_arrays(output / name, arrays)
            completed.append({
                "base_sample_id": key, "light_id": light_id, "output": name, "receivers": len(xyz),
                "negative_capture_points": int((capture < 0).any(-1).sum()),
                "negative_sky_points": int((sky < 0).any(-1).sum()),
            })
    return {"gaussians": len(model.get_xyz), "casters_before_direction_cull": len(casters[0]),
            "floor_shadow_casters": scope,
            "cache_builds": cache_builds, "completed": completed}
