"""A small declared scene for checking native CUDA, stage resume and moving cast shadows."""

import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud

from tennis_s1.bake import bake_chunk, join_chunks
from tennis_s1.fit import fit, model_from_checkpoint
from tennis_s1.inputs import Pinhole, digest
from tennis_s1.optics import field, receiver_corners, shadow_map, visible
from tennis_s1.relight import relight
from tennis_s1.state import load_state


def reference(path, stage=None):
    obj = {"path": str(path), "sha256": digest(path)}
    if stage is not None:
        obj["stage"] = stage
    return obj


def projection_check(camera, pinhole):
    xyz = np.array([[-0.4, 0.6, 0.2], [0, 0, 0.7], [1.2, -0.3, 0.5]])
    z = xyz @ pinhole.R.T + pinhole.t
    expected = (z @ pinhole.K.T)[:, :2] / z[:, 2:3]
    world = np.column_stack((xyz, np.ones(len(xyz))))
    clip = world @ camera.full_proj_transform.cpu().numpy()
    actual = ((clip[:, :2] / clip[:, 3:4] + 1) * [pinhole.width, pinhole.height] - 1) / 2
    error = float(np.max(np.abs(actual - expected)))
    if error > 3e-5 or np.max(np.abs(clip[:, 3] - z[:, 2])) > 1e-6:
        raise ValueError(f"Camera projection error: {error} px")
    return error


CASTER_SIGMA = 0.026
CASTER_OPACITY = 0.98
SHADOW_MAP_SIZE = 128
SHADOW_MAP_PADDING = 0.04
SHADOW_BIAS = 0.025


def finite_shadow_reference(casters, probes, corners, elevation, sign):
    """Analytic orthographic reference for the fixture's isotropic splats in the XZ solar plane."""
    sine, cosine = math.sin(elevation), math.cos(elevation)
    perpendicular = np.array([[-sine, 0.0, sign * cosine], [0.0, 1.0, 0.0]])
    forward = np.array([-sign * cosine, 0.0, -sine])
    footprint = corners @ perpendicular.T
    lower = footprint.min(0) - SHADOW_MAP_PADDING
    pitch = (footprint.max(0) + SHADOW_MAP_PADDING - lower) / SHADOW_MAP_SIZE

    # Each nearest-cell lookup samples its texel center. The EWA rasterizer adds
    # 0.3 px squared of low-pass variance in each screen dimension.
    cell = np.floor((probes @ perpendicular.T - lower) / pitch)
    centres = lower + (cell + 0.5) * pitch
    delta = centres[:, None, :] - (casters @ perpendicular.T)[None, :, :]
    variance = CASTER_SIGMA**2 + 0.3 * pitch**2
    alpha = CASTER_OPACITY * np.exp(-0.5 * np.sum(delta**2 / variance, axis=-1))
    closer = (casters @ forward)[None, :] < (probes @ forward)[:, None] - SHADOW_BIAS
    alpha = np.where(closer & (alpha >= 1 / 255), alpha, 0)
    # At least half the ray opacity must come from casters in front of the receiver.
    return 1 - np.prod(1 - alpha, axis=1) >= 0.5


def analytic_shadows(model, post_count, report):
    xyz, opacity, scale, rotation = field(model)
    # Probe a receiver with analytic z=0 to isolate light-space depth from learned camera depth.
    assert post_count < len(xyz)
    foreground = xyz[:, 2] >= 0
    caster_positions = xyz[foreground]
    casters = (
        caster_positions, torch.full_like(opacity[foreground], CASTER_OPACITY),
        torch.full_like(scale[foreground], CASTER_SIGMA), rotation[foreground],
    )
    corners = receiver_corners([[-4.25, -0.6, -0.01], [4.25, 0.6, 1.08]], xyz.device)
    points_np, corners_np = caster_positions.detach().cpu().numpy(), corners.cpu().numpy()
    distances = torch.linspace(0.04, 4.17, 620, device="cuda")
    spacing = float((distances[-1] - distances[0]) / (len(distances) - 1))
    for elevation in (15, 45, 75):
        angle = math.radians(elevation)
        ideal_length = 1 / math.tan(angle)
        for sign in (1, -1):
            direction = xyz.new_tensor([sign * math.cos(angle), 0, math.sin(angle)])
            light = shadow_map(direction, corners, casters, SHADOW_MAP_SIZE, SHADOW_MAP_PADDING)
            probes = torch.zeros((len(distances), 3), device="cuda")
            probes[:, 0] = -sign * distances
            expected_mask = finite_shadow_reference(points_np, probes.cpu().numpy(), corners_np, angle, sign)
            seen, inside = visible(probes, light, SHADOW_BIAS)
            hits = distances[inside & ~seen]
            if not len(hits) or not expected_mask.any():
                raise ValueError(f"Post never cast a shadow at elevation {elevation}")
            length = float(hits.max())
            reference_length = float(distances.cpu().numpy()[expected_mask].max())
            mismatches = int(np.count_nonzero(expected_mask != (inside & ~seen).cpu().numpy()))

            probes[:, 0].neg_()
            opposite, inside_other = visible(probes, light, SHADOW_BIAS)
            sun_side_hit = bool((~opposite & inside_other & (distances > 0.14)).any())
            board = xyz.new_tensor([
                [-sign * 0.45 / math.tan(angle), 0.36, 0],
                [-sign * 0.45 / math.tan(angle), 0.60, 0],
            ])
            board_visible, board_inside = visible(board, light, SHADOW_BIAS)
            board_check = bool(board_inside.all()) and board_visible.tolist() == [False, True]
            report.append({
                "elevation_deg": elevation, "sign": -sign, "length_m": length, "analytical_m": ideal_length,
                "finite_raster_m": reference_length, "profile_mismatches": mismatches,
                "sun_side_hit": sun_side_hit, "board_check": board_check,
            })
            if abs(length - reference_length) > spacing or mismatches > 1 or sun_side_hit or not board_check:
                raise ValueError(f"Wrong shadow profile: {report[-1]}")


def state_equal(expected, actual):
    if isinstance(expected, torch.Tensor):
        return expected.dtype == actual.dtype and torch.equal(expected.detach().cpu(), actual.detach().cpu())
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(state_equal(x, actual[k]) for k, x in expected.items())
    if isinstance(expected, (tuple, list)):
        return len(expected) == len(actual) and all(state_equal(x, y) for x, y in zip(expected, actual, strict=True))
    return type(expected) is type(actual) and expected == actual


def rendered_covariance(captured):
    log_scale, wxyz = (x.detach().cpu().numpy() for x in captured[4:6])
    rotation = Rotation.from_quat(wxyz, scalar_first=True).as_matrix()
    world_axes = rotation * np.exp(log_scale.astype(np.float64))[:, None, :]
    return world_axes @ world_axes.swapaxes(-1, -2)


def compare_resume(snapshot, resumed, control):
    actual, expected = resumed["gaussians"], control["gaussians"]
    differences = [float((x.detach() - y.detach()).abs().max()) for x, y in zip(actual[1:11], expected[1:11], strict=True)]
    covariance, reference = rendered_covariance(actual), rendered_covariance(expected)
    covariance_error = np.linalg.norm(covariance - reference, axis=(1, 2))
    reference_norm = np.linalg.norm(reference, axis=(1, 2))
    return {
        "resume_max_parameter_error": max(differences),
        "resume_max_noncovariance_parameter_error": max(differences[:3] + differences[5:]),
        "resume_covariance_relative_error": float(np.max(covariance_error / reference_norm)),
        "resume_camera_stack_matches": resumed["camera_stack"] == control["camera_stack"],
        "resume_rng_matches": state_equal(resumed["rng"], control["rng"]),
        "snapshot_iteration": snapshot["iteration"],
    }


def fixture_job(request, measured):
    out = Path(request["output"])
    out.mkdir(parents=True, exist_ok=False)
    cfg = request["config"]
    floor_x, floor_y = np.meshgrid(np.linspace(-4.2, 4.2, 41), np.linspace(-1, 1, 21))
    floor = np.stack((floor_x, floor_y, np.full_like(floor_x, -0.14)), axis=-1).reshape(-1, 3)
    fixture_post = np.column_stack((np.zeros(41), np.zeros(41), np.linspace(0, 1, 41)))
    board_y, board_z = np.meshgrid(np.linspace(0.28, 0.45, 8), np.linspace(0.16, 0.55, 17))
    board = np.stack((np.zeros_like(board_y), board_y, board_z), axis=-1).reshape(-1, 3)
    xyz = np.concatenate((fixture_post, board, floor)).astype(np.float32)
    pc = BasicPointCloud(xyz, np.full_like(xyz, 0.48), np.zeros_like(xyz))
    captures = {}
    R = np.diag([1.0, -1.0, -1.0])
    K = np.array([[61, 0, 42.3], [0, 72, 30.1], [0, 0, 1.0]])
    width, height = 96, 68
    Y, X = np.mgrid[:height, :width]
    for i, offset in enumerate((0.0, 0.2, -0.3, 0.4)):
        key = f"fixture-{i}"
        texture = np.stack((0.4 + X / 480, 0.5 + Y / 620, 0.34 + (X + Y) / 560), -1)
        source = out / f"{key}.png"
        Image.fromarray(np.rint(texture * 255).astype(np.uint8)).save(source)
        captures[key] = Pinhole(key, K.copy(), R.copy(), np.array([-offset, 0.22, 3.8]), width, height, source)

    with measured("analytic-optics") as journal:
        cold = GaussianModel(3)
        cold.create_from_pcd(pc, 1.5)
        journal["gaussians"] = len(cold.get_xyz)
        journal["projection_max_px"] = projection_check(captures["fixture-0"].camera(), captures["fixture-0"])
        journal["shadows"] = []
        analytic_shadows(cold, len(fixture_post), journal["shadows"])
        del cold

    fixture = (captures, 1.5, pc)
    partial, final, straight = (out / name for name in ("geometry-step1.pt", "geometry.pt", "geometry-control.pt"))
    def geometry_run(path, steps, resume=None):
        return {**request, "stage": "geometry", "output": path, "stop_after_step": steps, "resume": resume}

    with measured("geometry-resume") as journal:
        end = cfg["schedule"]["geometry_steps"]
        journal["control"] = fit(geometry_run(straight, end), fixture, fixture_snapshot=(1, partial))
        snapshot = reference(partial, "geometry")
        journal["snapshot_sha256"] = snapshot["sha256"]
        restore, saved = model_from_checkpoint(snapshot)
        journal["restore_exact"] = state_equal(saved["gaussians"], restore.capture())
        if not journal["restore_exact"]:
            raise ValueError("Geometry checkpoint tensors or Adam buffers changed while loading")
        del restore
        journal["resumed"] = fit(geometry_run(final, end, snapshot), fixture)
        left, right = (load_state(pt, digest(pt), "geometry") for pt in (final, straight))
        journal.update(compare_resume(saved, left, right))
        loss_difference = abs(journal["resumed"]["loss"] - journal["control"]["loss"])
        journal["resume_loss_error"] = loss_difference
        # CUDA gradient accumulation can move the numerically underdetermined
        # quaternion of an almost isotropic Gaussian. Guard the world covariance
        # after the update and require every saved raw parameter to load exactly.
        if (
            journal["resume_max_noncovariance_parameter_error"] > 2e-5
            or journal["resume_covariance_relative_error"] > 1e-4
            or not journal["resume_camera_stack_matches"]
            or not journal["resume_rng_matches"]
            or loss_difference > 1e-6
            or journal["resumed"]["camera_ids"] != journal["control"]["camera_ids"][1:]
        ):
            raise ValueError("Geometry resume changed the optimization trajectory")

    geometry_sha = left["geometry_sha256"]
    geometry = reference(final, "geometry")
    with measured("bake") as journal:
        model, saved = model_from_checkpoint(geometry)
        chunks = []
        start = 0
        while True:
            chunk = out / f"bake-{start}.pt"
            run = bake_chunk(model, saved["geometry_sha256"], cfg["bake"], start, 256, chunk)
            chunks.append(reference(chunk))
            start = run["stop"]
            if start == run["total_occupied"]:
                break
        volume = out / "bake.pt"
        journal.update(join_chunks(chunks, model, saved["geometry_sha256"], cfg["bake"], volume))
        journal["chunks"] = len(chunks)
        del model, saved
    bake = reference(volume)

    with measured("material-resume") as journal:
        partial = out / "material-step1.pt"
        material = out / "material.pt"
        run = dict(request, stage="material", geometry=geometry, bake=bake)
        journal["first"] = fit(dict(run, output=partial, stop_after_step=1), fixture)
        journal["resumed"] = fit(dict(
            run, output=material, stop_after_step=cfg["schedule"]["material_steps"], resume=reference(partial)
        ), fixture)
        if journal["resumed"]["geometry_sha256"] != geometry_sha:
            raise ValueError("Material resume changed geometry")

    with measured("linear-render") as journal:
        journal.update(relight(dict(
            request,
            output=out / "images",
            material=reference(material, "material"),
            bake=bake,
        ), captures))
