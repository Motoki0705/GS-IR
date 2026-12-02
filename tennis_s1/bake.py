"""Sparse occupied-cell batches for the GS-IR ambient-occlusion volume."""

from itertools import product

import nvdiffrast.torch as dr
import torch
from gs_ir import _C as gs_ir_ext, recon_occlusion
from baking import get_envmap_dirs
from pbr.light import cube_to_dir
from utils.graphics_utils import getProjectionMatrix
from utils.sh_utils import components_from_spherical_harmonics

from tennis_s1.inputs import digest, object_id
from tennis_s1.optics import field, lite_depth
from tennis_s1.state import save_state
from tennis_s1.timing import Timings


DEGREE = 4


def occupied_indices(xyz, bound, resolution):
    if resolution < 2 or bound <= 0:
        raise ValueError("Invalid occlusion grid")
    xyz = xyz[(xyz.abs() <= bound).all(-1)]
    origin = ((xyz + bound) * ((resolution - 1) / (2 * bound))).floor().long()
    neighbors = torch.tensor(list(product((0, 1), repeat=3)), dtype=torch.long, device=xyz.device)
    cells = (origin[:, None] + neighbors).clamp_(0, resolution - 1)
    flat = (cells * cells.new_tensor([resolution**2, resolution, 1])).sum(-1)
    if not flat.numel():
        raise ValueError("No Gaussian centers fall inside the occlusion grid")
    return flat.flatten().unique(sorted=True)


def grid_indices(flat, resolution):
    return torch.stack((flat // resolution**2, flat // resolution % resolution, flat % resolution), -1)


@torch.no_grad()
def bake_chunk(model, geometry_sha, config, start, limit, output, *, measure=False):
    gaussians = field(model)
    xyz, _, scales, _ = gaussians
    bound, resolution, size = (config[k] for k in ("bound", "resolution", "cubemap_px"))
    distance, near = config["occlusion_distance"], config["near"]
    if not (size >= 8 and 0 < near < distance) or limit < 1:
        raise ValueError("Invalid bake observation settings")
    occupied = occupied_indices(xyz, bound, resolution)
    stop = min(start + limit, len(occupied))
    if not 0 <= start < stop:
        raise ValueError("Bake range is outside the occupied-cell list")
    chosen = occupied[start:stop]
    positions = grid_indices(chosen, resolution) * (2 * bound / (resolution - 1)) - bound
    solid_angles, envmap_dirs = get_envmap_dirs([config["sh_height"], config["sh_height"] * 2])
    basis = (components_from_spherical_harmonics(DEGREE, envmap_dirs) * solid_angles).flatten(0, 1)
    a = (torch.arange(size, device=xyz.device) + 0.5) * (2 / size) - 1
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    ray_norm = (xx.square() + yy.square() + 1).sqrt()
    projection = getProjectionMatrix(near, distance * 2, torch.pi / 2, torch.pi / 2).to(xyz)
    axes = xyz.new_tensor([0., 1., 0.])
    support = 3 * scales.amax(1)
    coefficients = []
    timing = Timings(measure)
    for i, position in enumerate(positions):
        started = timing.start()
        keep = ((xyz - position).abs() < (distance + support[:, None])).all(-1)
        local = tuple(values[keep] for values in gaussians)
        faces = []
        for side in range(6):
            forward = cube_to_dir(side, axes[0], axes[0])
            right = cube_to_dir(side, axes[1], axes[0]) - forward
            down = cube_to_dir(side, axes[0], axes[1]) - forward
            w2c = torch.eye(4, device=xyz.device)
            w2c[:3, :3] = torch.stack((right, down, forward))
            w2c[:3, 3] = -w2c[:3, :3] @ position
            z = lite_depth(local, w2c, projection, size, (1.0, 1.0), near)
            faces.append((z * ray_norm)[..., None])
        depth = dr.texture(
            torch.stack(faces)[None], envmap_dirs[None].contiguous(), filter_mode="nearest", boundary_mode="cube"
        )[0].flatten()
        open_sky = ((depth == 0) | (depth >= distance)).float()
        coefficients.append((open_sky @ basis)[:, None])
        timing.stop(started, "warmup" if i < 8 else "cell", len(local[0]))
    coefficients = torch.stack(coefficients).cpu()
    if not torch.isfinite(coefficients).all():
        raise ValueError("Nonfinite baked coefficients")
    save_state(output, {
        "schema": "tennis_s1_bake_chunk_v1", "geometry_sha256": geometry_sha,
        "config": config, "start": start, "stop": stop, "total": len(occupied),
        "index": chosen.cpu(), "coefficients": coefficients,
    })
    return {"start": start, "stop": stop, "total_occupied": len(occupied), "faces": 6 * (stop - start),
            "cell_wall_times": timing.summary()}


def probe_native_bake(model, geometry_sha, config, limit, output):
    """Time slices across the spatially sorted occupied grid without joining them."""
    total = len(occupied_indices(model.get_xyz, config["bound"], config["resolution"]))
    if limit < 32 or total < 5 * limit:
        raise ValueError("Native bake probe requires five non-overlapping slices")
    starts = [i * (total - limit) // 4 for i in range(5)]
    return {"total_occupied": total, "config": config, "slices": [
        bake_chunk(model, geometry_sha, config, start, limit, output / f"slice-{i}.pt", measure=True)
        for i, start in enumerate(starts)
    ]}


def join_chunks(references, model, geometry_sha, config, output):
    bound, resolution = config["bound"], config["resolution"]
    occupied = occupied_indices(model.get_xyz, bound, resolution).cpu()
    stop = 0
    coefficients = []
    for ref in references:
        if digest(ref["path"]) != ref["sha256"]:
            raise ValueError("Bake chunk hash mismatch")
        obj = torch.load(ref["path"], map_location="cpu", weights_only=True)
        prior, stop = stop, obj["stop"]
        if (
            obj["schema"] != "tennis_s1_bake_chunk_v1" or obj["geometry_sha256"] != geometry_sha
            or obj["config"] != config or obj["start"] != prior or not prior < stop <= len(occupied)
            or obj["total"] != len(occupied) or not obj["index"].equal(occupied[prior:stop])
            or obj["coefficients"].shape != (stop - prior, DEGREE**2, 1)
            or not torch.isfinite(obj["coefficients"]).all()
        ):
            raise ValueError("Invalid or noncontiguous bake chunks")
        coefficients.append(obj["coefficients"])
    if stop != len(occupied):
        raise ValueError(f"Incomplete bake: {stop}/{len(occupied)} occupied cells")
    ids = torch.full((resolution**3,), -1, dtype=torch.int32, device="cuda")
    ids[occupied.cuda()] = torch.arange(len(occupied), dtype=torch.int32, device="cuda")
    ids = ids.reshape((resolution,) * 3)
    for _ in range(3 * resolution):
        if not (ids < 0).any():
            break
        gs_ir_ext.dialate_occlusion_ids(ids)
    if (ids < 0).any():
        raise RuntimeError("GS-IR did not fill the bake grid")
    save_state(output, {
        "schema": "tennis_s1_bake_volume_v1", "geometry_sha256": geometry_sha,
        "config": config, "occlusion_ids": ids.cpu(), "coefficients": torch.cat(coefficients),
        "chunks_sha256": object_id([ref["sha256"] for ref in references]),
    })
    return {"total_occupied": len(occupied)}


def load_volume(reference, geometry_sha):
    path = reference["path"]
    if digest(path) != reference["sha256"]:
        raise ValueError("Baked volume hash mismatch")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["schema"] != "tennis_s1_bake_volume_v1" or obj["geometry_sha256"] != geometry_sha:
        raise ValueError("Baked volume belongs to different geometry")
    return {**obj, "occlusion_ids": obj["occlusion_ids"].cuda(), "coefficients": obj["coefficients"].cuda()}


def ambient_visibility(volume, points, normals, support):
    bound = volume["config"]["bound"]
    inside = support[..., 0] & (points.abs() <= bound).all(-1)
    value = torch.ones_like(support, dtype=points.dtype)
    if inside.any():
        selected = int(inside.sum())
        value[inside] = recon_occlusion(
            1, selected, bound, points[inside].contiguous(), normals[inside].contiguous(),
            volume["coefficients"], volume["occlusion_ids"], points.new_tensor([-bound] * 3 + [bound] * 3),
            degree=DEGREE,
        ).clamp(0, 1)
    return value, inside
