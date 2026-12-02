"""A small declared scene for checking native CUDA, stage resume and moving cast shadows."""

import math
from pathlib import Path

import numpy as np
from PIL import Image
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


def analytic_shadows(model, post_count):
    xyz, opacity, scale, rotation = field(model)
    # The foreground contains Gaussian samples of a 1 m post and a thin board.
    # Probe a receiver with analytic z=0 to isolate light-space depth from learned camera depth.
    assert post_count < len(xyz)
    foreground = xyz[:, 2] >= 0
    casters = (
        xyz[foreground], torch.full_like(opacity[foreground], 0.98),
        torch.full_like(scale[foreground], 0.026), rotation[foreground],
    )
    corners = receiver_corners([[-4.25, -0.6, -0.01], [4.25, 0.6, 1.08]], xyz.device)
    distances = torch.linspace(0.04, 4.17, 620, device="cuda")
    report = []
    for elevation in (15, 45, 75):
        angle = math.radians(elevation)
        expected = 1 / math.tan(angle)
        for sign in (1, -1):
            direction = xyz.new_tensor([sign * math.cos(angle), 0, math.sin(angle)])
            light = shadow_map(direction, corners, casters, 128, 0.04)
            points = torch.zeros((len(distances), 3), device="cuda")
            points[:, 0] = -sign * distances
            seen, inside = visible(points, light, 0.025)
            points[:, 0].neg_()
            opposite, inside_other = visible(points, light, 0.025)
            hits = distances[inside & ~seen]
            if not len(hits):
                raise ValueError(f"Post never cast a shadow at elevation {elevation}")
            length = float(hits.max())
            if abs(length - expected) > 0.16 or (~opposite & inside_other & (distances > 0.14)).any():
                raise ValueError(f"Wrong post length or direction: {elevation=} {sign=} {length=} {expected=}")
            board = xyz.new_tensor([
                [-sign * 0.45 / math.tan(angle), 0.36, 0],
                [-sign * 0.45 / math.tan(angle), 0.60, 0],
            ])
            board_visible, board_inside = visible(board, light, 0.025)
            if not board_inside.all() or board_visible.tolist() != [False, True]:
                raise ValueError("Thin board did not produce a local first-depth shadow")
            report.append({"elevation_deg": elevation, "sign": -sign, "length_m": length, "analytical_m": expected})
    return report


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
        journal["shadows"] = analytic_shadows(cold, len(fixture_post))
        del cold

    fixture = (captures, 1.5, pc)
    partial, final, straight = (out / name for name in ("geometry-step1.pt", "geometry.pt", "geometry-control.pt"))
    def geometry_run(path, steps, resume=None):
        return {**request, "stage": "geometry", "output": path, "stop_after_step": steps, "resume": resume}

    with measured("geometry-resume") as journal:
        journal["first"] = fit(geometry_run(partial, 1), fixture)
        journal["resumed"] = fit(geometry_run(final, cfg["schedule"]["geometry_steps"], reference(partial)), fixture)
        journal["control"] = fit(geometry_run(straight, cfg["schedule"]["geometry_steps"]), fixture)
        left, right = (load_state(pt, digest(pt), "geometry") for pt in (final, straight))
        journal["resume_max_parameter_error"] = max(
            float((x - y).abs().max()) for x, y in zip(left["gaussians"][1:11], right["gaussians"][1:11], strict=True)
        )
        if journal["resume_max_parameter_error"] > 2e-5 or left["camera_stack"] != right["camera_stack"]:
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
