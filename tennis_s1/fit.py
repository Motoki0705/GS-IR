"""Bounded GS-IR RGB/normal and PBR optimizations using the frozen scene."""

from argparse import ArgumentParser
import math
from pathlib import Path
import random

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F

from arguments import OptimizationParams, PipelineParams
from gaussian_renderer import render
from gs_ir import IrradianceVolumes
from pbr import CubemapLight, get_brdf_lut, pbr_shading
from scene.dataset_readers import fetchPly
from scene.gaussian_model import GaussianModel
from train import get_envmap_dirs, get_masked_tv_loss, get_tv_loss
from utils.loss_utils import ssim

from tennis_s1.bake import ambient_visibility, load_volume
from tennis_s1.inputs import captured_cameras, digest, object_id, read_json
from tennis_s1.optics import OPACITY_THRESHOLD
from tennis_s1.state import checkpoint_source, freeze, geometry_id, load_state, restore_model, restore_rng, rng_state, save_state
from tennis_s1.timing import Timings


def upstream_parameters(constructor):
    parser = ArgumentParser()
    group = constructor(parser)
    return group.extract(parser.parse_args([]))


def optimizer_args(schedule):
    opt = upstream_parameters(OptimizationParams)
    opt.iterations = schedule["geometry_steps"] + schedule["material_steps"]
    opt.position_lr_max_steps = schedule["geometry_steps"]
    return opt


def stage_limit(config, stage):
    total = config["schedule"][f"{stage}_steps"]
    if config["mode"] == "benchmark":
        limit = config["benchmark_limits"][stage]
        if not isinstance(limit, int) or not 1 <= limit < total:
            raise ValueError(f"Invalid benchmark limit for {stage}: {limit}")
        return limit
    return total


def require_completed(saved, stage):
    if saved["iteration"] != stage_limit(saved["contract"]["config"], stage):
        raise ValueError(f"The {stage} stage is incomplete")


def check_resume(prior, identity, extension):
    expected = identity
    if extension is not None:
        ref = extension["request"]
        if digest(ref["path"]) != ref["sha256"]:
            raise ValueError("The prior benchmark request hash changed")
        earlier = read_json(ref["path"], "tennis_s1_request_v1")
        old, current = earlier["config"], identity["config"]
        if (earlier["stage"] != "geometry" or identity["stage"] != "geometry"
                or old["mode"] != "benchmark" or current["mode"] not in ("benchmark", "production")):
            raise ValueError("Only a completed geometry benchmark can extend into a full-capture run")
        old_limit = stage_limit(old, "geometry")
        if not (earlier["stop_after_step"] == prior["iteration"] == old_limit < stage_limit(current, "geometry")):
            raise ValueError("The geometry extension must resume its completed prior benchmark")
        # The launcher has already verified that both runtimes use the same native build.
        prior_config = {**current, "mode": "benchmark",
                        "runtime_lock_sha256": extension["runtime"]["sha256"]}
        if current["mode"] == "production":
            # Only the downstream AO sampling grid changes when promoting geometry.
            prior_config["bake"] = {
                **current["bake"],
                **{name: old["bake"][name] for name in ("resolution", "cubemap_px", "sh_height")},
            }
            prior_config["benchmark_limits"] = old["benchmark_limits"]
        else:
            prior_config["benchmark_limits"] = {**current["benchmark_limits"], "geometry": old_limit}
        if old != prior_config:
            raise ValueError("The benchmark extension changed a training option")
        expected = {**identity, "config": prior_config}
    if prior["contract_sha256"] != object_id(expected):
        raise ValueError("Resume changed the stage, scene, schedule, bake input or capture order")


def model_from_checkpoint(reference):
    stage = reference["stage"]
    if stage not in ("geometry", "material"):
        raise ValueError("Expected a fitted checkpoint")
    saved = load_state(reference["path"], reference["sha256"], stage)
    model = GaussianModel(3)
    restore_model(model, saved, optimizer_args(saved["contract"]["schedule"]))
    return model, saved


def lighting_modules(config):
    bound = config["bound"]
    light = CubemapLight(base_res=config["fit_cubemap_px"]).cuda()
    irradiance = IrradianceVolumes(aabb=torch.tensor([-bound] * 3 + [bound] * 3, device="cuda")).cuda()
    return light, irradiance


def gbuffer(camera, model, pipe, black):
    output = render(camera, model, pipe, black, depth_opacity_threshold=OPACITY_THRESHOLD)
    alpha = output["opacity_map"].permute(1, 2, 0)
    depth = output["depth_map"].permute(1, 2, 0)
    normals = output["normal_map"].permute(1, 2, 0).contiguous()
    support = (depth > 0) & (normals != 0).any(-1, keepdim=True)
    rays = camera.pinhole_rays()
    points = camera.camera_center + rays * depth
    view = -F.normalize(rays, dim=-1)
    albedo = output["albedo_map"].permute(1, 2, 0) / alpha.clamp_min(1e-6)
    roughness = 0.04 + 0.96 * output["roughness_map"].permute(1, 2, 0) / alpha.clamp_min(1e-6)
    metal = output["metallic_map"].permute(1, 2, 0) / alpha.clamp_min(1e-6)
    return normals, points, view, alpha, support, albedo, roughness.clamp(0.04, 1), metal.clamp(0, 1)


def linear_srgb(image):
    return torch.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055).pow(2.4))


def fitted_shading(g, volume, light, irradiance, brdf_lut):
    normals, points, view, alpha, support, albedo, roughness, metal = g
    occlusion, inside = ambient_visibility(volume, points, normals, support)
    incident = torch.zeros_like(albedo)
    if inside.any():
        incident[inside] = irradiance.query_irradiance(
            points[inside].contiguous(), normals[inside].contiguous()
        ).expand(-1, 3)
    image = pbr_shading(
        light, normals, view, albedo, roughness, support, metallic=metal,
        occlusion=occlusion, irradiance=incident, brdf_lut=brdf_lut, linear_output=True,
    )["render_rgb"]
    return image * alpha


def fit(request, fixture=None, *, fixture_snapshot=None):
    stage = request["stage"]
    config, schedule = request["config"], request["config"]["schedule"]
    if stage not in ("geometry", "material"):
        raise ValueError("Invalid fit stage")
    geometry = stage == "geometry"
    target = stage_limit(config, stage)
    full_captures = config["mode"] in ("production", "benchmark")
    if full_captures and (schedule != {"geometry_steps": 30_000, "material_steps": 10_000}
                                            or config["long_side"] is not None):
        raise ValueError("Full-capture modes expect the native images and approved 30k + 10k schedule")
    if min(schedule.values()) <= 0 or config["lighting"]["fit_cubemap_px"] < 64:
        raise ValueError("Invalid schedule or fitted light resolution")
    if fixture is None:
        scene = Path(config["scene"])
        split, extent = captured_cameras(scene)
        capture_ids = config["capture_ids"]
        if (full_captures and capture_ids is not None) or config["mode"] not in ("production", "smoke", "benchmark"):
            raise ValueError("Invalid capture subset for the selected mode")
        captures = split["train"]
        pc = None
        if geometry and not request.get("resume"):
            pc = fetchPly(str(scene / "sparse/0/points3D.ply"))
    else:
        captures, extent, pc = fixture
        capture_ids = None
    order = list(captures) if capture_ids is None else capture_ids
    if not order or len(order) != len(set(order)) or set(order) - set(captures):
        raise ValueError("The capture IDs must be a unique subset of the frozen training split")
    identity = {"stage": stage, "config": config, "schedule": schedule, "capture_ids": order}
    if not geometry:
        identity.update(
            geometry_checkpoint_sha256=request["geometry"]["sha256"], bake_sha256=request["bake"]["sha256"]
        )
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    opt = optimizer_args(schedule)
    pipe = upstream_parameters(PipelineParams)
    model = GaussianModel(3)
    source_hash, sampler, step = None, [], 0
    if geometry and not request.get("resume"):
        model.create_from_pcd(pc, extent)
        model.training_setup(opt)

    if not geometry:
        first = checkpoint_source(request, "geometry")
        require_completed(first, "geometry")
        if first["contract"]["schedule"] != schedule or first["contract"]["config"] != config:
            raise ValueError("Material fitting requires matching completed geometry")
        source_hash = first["geometry_sha256"]
        volume = load_volume(request["bake"], source_hash)
        light, irradiance = lighting_modules(config["lighting"])
        light_optimizer = torch.optim.Adam(
            [*light.parameters(), *irradiance.parameters()], lr=opt.opacity_lr
        )
        brdf_lut = get_brdf_lut().cuda()
        envmap_dirs = get_envmap_dirs([128, 256])
        if not request.get("resume"):
            restore_model(model, first, opt)
        del first

    if request.get("resume"):
        ref = request["resume"]
        prior = load_state(ref["path"], ref["sha256"], stage)
        check_resume(prior, identity, request.get("extend_resume"))
        restore_model(model, prior, opt)
        step, sampler = prior["iteration"], prior["camera_stack"].copy()
        if len(sampler) != len(set(sampler)) or set(sampler) - set(order):
            raise ValueError("Invalid resumed sampler")
        if not geometry:
            light.load_state_dict(prior["cubemap"], strict=True)
            irradiance.load_state_dict(prior["irradiance"], strict=True)
            light_optimizer.load_state_dict(prior["light_optimizer"])
        restore_rng(prior["rng"])
        del prior

    if not geometry:
        if geometry_id(model) != source_hash:
            raise ValueError("Material fitting must start from the frozen geometry")
        freeze(model)
    end = request["stop_after_step"]
    if not isinstance(end, int) or not 0 <= step < end <= target:
        raise ValueError(f"Invalid {stage} range {step}..{end} for total {target}")
    if fixture_snapshot is not None and (fixture is None or not step < fixture_snapshot[0] < end):
        raise ValueError("A smoke snapshot must be inside a fixture run")

    def checkpoint(path, iteration):
        geometry_sha = geometry_id(model)
        if not geometry and geometry_sha != source_hash:
            raise RuntimeError("Material fitting modified the frozen geometry")
        value = {
            "schema": "tennis_s1_checkpoint_v1", "stage": stage, "iteration": iteration,
            "contract": identity, "contract_sha256": object_id(identity), "geometry_sha256": geometry_sha,
            "gaussians": model.capture(), "camera_stack": sampler, "rng": rng_state(),
        }
        if not geometry:
            value.update(cubemap=light.state_dict(), irradiance=irradiance.state_dict(), light_optimizer=light_optimizer.state_dict())
        save_state(path, value)
        return geometry_sha

    black = torch.zeros(3, device="cuda")
    seen = []
    timing = Timings(config["mode"] == "benchmark")
    densification = []
    opacity_resets = []
    first_dense = (opt.densify_from_iter // opt.densification_interval + 1) * opt.densification_interval
    for i in range(step + 1, end + 1):
        start = timing.start()
        count = len(model.get_xyz)
        densify = geometry and opt.densify_from_iter < i < opt.densify_until_iter and i % opt.densification_interval == 0
        if not sampler:
            sampler = order.copy()
        key = sampler.pop(random.randrange(len(sampler)))
        seen.append(key)
        camera = captures[key].camera(config["long_side"])
        target_image = camera.original_image.cuda()
        if geometry:
            if i % 1000 == 0:
                model.oneupSHdegree()
            output = render(camera, model, pipe, black, derive_normal=True)
            normal, from_depth = output["normal_map"], output["normal_map_from_depth"]
            valid = output["normal_from_depth_mask"]
            if not valid.any():
                raise ValueError(f"{key}: no depth-supported surface normals")
            image = output["render"]
            loss = (1 - opt.lambda_dssim) * F.l1_loss(image, target_image)
            loss += opt.lambda_dssim * (1 - ssim(image, target_image))
            loss += F.l1_loss(normal[:, valid], from_depth[:, valid]) + get_tv_loss(target_image, normal)
        else:
            G = gbuffer(camera, model, pipe, black)
            _, _, _, _, support, albedo, roughness, metal = G
            if not support.any():
                raise ValueError(f"{key}: no front-supported material")
            light.build_mips()
            image = fitted_shading(G, volume, light, irradiance, brdf_lut)
            loss = F.l1_loss(image.permute(2, 0, 1), linear_srgb(target_image))
            material = torch.cat((albedo, roughness, metal), -1).permute(2, 0, 1)
            loss += get_masked_tv_loss(support.permute(2, 0, 1), target_image, material)
            loss += 0.001 * ((1 - roughness[support]).mean() + metal[support].mean())
            env = dr.texture(
                light.base[None], envmap_dirs[None].contiguous(), filter_mode="linear", boundary_mode="cube"
            )[0]
            loss += 0.01 * ((env[1:] - env[:-1]).square().mean() + (env[:, 1:] - env[:, :-1]).square().mean())
        if not torch.isfinite(loss):
            raise RuntimeError(f"{stage} diverged at {i} ({key})")
        loss.backward()
        with torch.no_grad():
            if geometry and i < opt.densify_until_iter:
                mask, radii = output["visibility_filter"], output["radii"]
                model.max_radii2D[mask] = torch.maximum(model.max_radii2D[mask], radii[mask])
                model.add_densification_stats(output["viewspace_points"], mask)
                if densify:
                    pruning = 20 if i > opt.opacity_reset_interval else None
                    model.densify_and_prune(opt.densify_grad_threshold, 0.005, extent, pruning)
                    densification.append({
                        "step": i, "before": count, "after": len(model.get_xyz),
                        "size_pruning": pruning is not None,
                    })
                if i % opt.opacity_reset_interval == 0:
                    model.reset_opacity()
                    opacity_resets.append(i)
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            if geometry:
                model.update_learning_rate(i)
            else:
                light_optimizer.step()
                light_optimizer.zero_grad(set_to_none=True)
                light.clamp_(min=0)

        if i <= step + (40 if geometry else 20):
            group = "warmup"
        elif densify:
            group = "densification_updates"
        elif not geometry:
            group = "material"
        elif i < first_dense:
            group = "before_first_densification"
        elif i < first_dense + opt.densification_interval:
            group = "after_first_densification"
        else:
            group = "later_densification"
        timing.stop(start, group, count)
        if fixture_snapshot is not None and i == fixture_snapshot[0]:
            checkpoint(fixture_snapshot[1], i)

    geometry_sha = checkpoint(request["output"], end)
    return {
        "first_step": step + 1, "last_step": end, "steps": end - step,
        "gaussians": len(model.get_xyz), "loss": float(loss.detach()), "geometry_sha256": geometry_sha,
        "camera_ids": seen if fixture is not None or config["mode"] == "smoke" else None,
        "captures_available": len(order), "captures_used": len(set(seen)),
        "densification": densification, "opacity_resets": opacity_resets, "step_wall_times": timing.summary(),
        "checkpoint_sha256": digest(request["output"]),
    }
