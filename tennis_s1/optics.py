"""GS-IR lite rasterization for first supported depth and orthographic sun visibility."""

from itertools import product
from math import isfinite, log, sqrt

import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import _C


OPACITY_THRESHOLD = 0.5
ALPHA_SUPPORT_SIGMAS = sqrt(2 * log(255))


def field(model):
    return (model.get_xyz, model.get_opacity, model.get_scaling, model.get_rotation)


def lite_depth(gaussians, w2c, projection, size, tan, near, *, orthographic=False, blocker_indices=None):
    xyz, opacity, scale, rotation = gaussians
    if not len(xyz):
        return torch.zeros((size, size), device=w2c.device)
    view = w2c.T.contiguous()
    empty = xyz.new_empty(0)
    args = (
        xyz.new_zeros(3), xyz, xyz.new_zeros((len(xyz), 3)), opacity, scale, rotation, empty, empty,
        torch.linalg.solve(w2c[:3, :3], -w2c[:3, 3]),
        view, (view @ projection.T).contiguous(), 1.0, tan[0], tan[1], size, size, 0, False, False,
        orthographic, near, OPACITY_THRESHOLD,
    )
    if blocker_indices is not None:
        args += (blocker_indices,)
    return _C.lite_rasterize_gaussians(*args)[-1][0]


def light_axes(direction):
    direction = F.normalize(direction, dim=0)
    forward = -direction
    reference = torch.eye(3, device=direction.device)[forward.abs().argmin()]
    right = F.normalize(torch.linalg.cross(reference, forward), dim=0)
    down = torch.linalg.cross(forward, right)
    return torch.stack((right, down, forward))


def light_view(direction, receivers, gaussians, padding):
    """Fit the receiver footprint in XY and start z in front of the outermost caster."""

    rotation = light_axes(direction)
    forward = rotation[2]
    footprint = receivers @ rotation.T
    pad = float(padding)
    if not isfinite(pad) or pad <= 0:
        raise ValueError("Positive shadow-map padding is required")
    low, high = footprint[:, :2].amin(0) - pad, footprint[:, :2].amax(0) + pad
    half = (high - low) * 0.5
    xyz, _, scales, _ = gaussians
    caster_z = xyz @ forward
    support = scales.amax(1) * 3
    start_z, end_z = footprint[:, 2].amin(), footprint[:, 2].amax()
    if len(caster_z):
        start_z = torch.minimum((caster_z - support).amin(), start_z)
        end_z = torch.maximum((caster_z + support).amax(), end_z)
    start_z, end_z = start_z - pad, end_z + pad
    w2c = torch.eye(4, device=direction.device)
    w2c[:3, :3] = rotation
    w2c[:2, 3] = -(high + low) * 0.5
    w2c[2, 3] = -start_z
    projection = torch.eye(4, device=direction.device)
    projection[0, 0], projection[1, 1] = half.reciprocal()
    projection[2, 2] = (end_z - start_z).reciprocal()
    return w2c, projection, half


def receiver_corners(bounds, device):
    low, high = torch.as_tensor(bounds, dtype=torch.float32, device=device)
    if not torch.isfinite(low).all() or not torch.isfinite(high).all() or not (high > low).all():
        raise ValueError("Receiver bounds must be a finite, nonempty 3D box")
    corners = torch.tensor(list(product((False, True), repeat=3)), device=device)
    return torch.where(corners, high, low)


def caster_mask(direction, receivers, xyz, scales, size, padding):
    """Conservatively intersect each splat with the light-facing receiver column."""
    rotation = light_axes(direction)
    footprint = receivers @ rotation.T
    low, high = footprint.amin(0), footprint.amax(0)
    centers = xyz @ rotation.T
    # The rasterizer adds 0.3 px² of variance. Use the largest 3D sigma
    # so that even elongated Gaussians crossing the boundary survive.
    pitch = (high[:2] - low[:2] + 2 * padding) / size
    scale = scales.amax(1)
    xy_support = ALPHA_SUPPORT_SIGMAS * (scale[:, None].square() + 0.3 * pitch.square()).sqrt()
    overlap = ((centers[:, :2] + xy_support >= low[:2] - padding)
               & (centers[:, :2] - xy_support <= high[:2] + padding)).all(-1)
    return overlap & (centers[:, 2] - ALPHA_SUPPORT_SIGMAS * scale <= high[2] + padding)


def column_casters(direction, receivers, gaussians, size, padding):
    keep = caster_mask(direction, receivers, gaussians[0], gaussians[2], size, padding)
    return tuple(values[keep] for values in gaussians)


def weather_box_mask(xyz, plan):
    box = plan["weather_box"]
    matrix = torch.as_tensor(plan["nht_from_reference_court"], dtype=torch.float64, device=xyz.device)
    bounds = matrix.new_tensor([box["minimum_m"], box["maximum_m"]])
    if (box["reference_court"] != "court-000" or bounds.shape != (2, 3)
            or not torch.isfinite(bounds).all() or not (bounds[1] > bounds[0]).all()):
        raise ValueError("Invalid shared weather box")
    inverse = torch.linalg.inv(matrix)
    metric = xyz.to(matrix.dtype) @ inverse[:3, :3].T + inverse[:3, 3]
    return ((metric >= bounds[0]) & (metric <= bounds[1])).all(-1)


def shadow_map(direction, receivers, gaussians, size, padding, *, crop_casters=False, stats=None):
    if crop_casters:
        gaussians = column_casters(direction, receivers, gaussians, size, padding)
    w2c, projection, half = light_view(direction, receivers, gaussians, padding)
    depth = lite_depth(
        gaussians, w2c, projection, size, half.tolist(), 0.0, orthographic=True
    )
    if stats is not None:
        stats.update(casters=len(gaussians[0]), pitch_scene_units=(2 * half / size).tolist(),
                     depth_texel_fraction=float((depth > 0).float().mean()))
    return w2c, projection, depth


def with_floor_depth_bias(light_map, floor_normal, texels):
    """Add a constant and a floor-slope depth offset in light-space texels."""
    if not isfinite(texels) or texels < 0:
        raise ValueError("Shadow depth bias must be finite and non-negative")
    if texels == 0:
        return light_map
    w2c, projection, depth = light_map
    normal = w2c[:3, :3] @ floor_normal
    if not torch.isfinite(normal).all() or normal[2].abs() <= 1e-6 * normal.norm():
        raise ValueError("Shadow depth bias requires a non-grazing aligned floor normal")
    pitch = 2 / (depth.shape[0] * projection.diag()[:2].abs())
    floor_slope = (normal[:2] / normal[2]).abs() * pitch
    offset = texels * (pitch.max() + floor_slope.max())
    return w2c, projection, torch.where(depth > 0, depth + offset, depth)


def light_coordinates(points, light_map):
    w2c, projection, depth = light_map
    local = points @ w2c[:3, :3].T + w2c[:3, 3]
    xy = local[..., :2] * projection.diag()[:2]
    texel = (xy + 1) * (depth.shape[0] / 2)
    inside = (xy.abs() < 1).all(-1) & (local[..., 2] > 0) & (local[..., 2] * projection[2, 2] < 1)
    return texel, inside, local[..., 2]


def visible(points, light_map, bias):
    depth = light_map[2]
    texel, inside, receiver_depth = light_coordinates(points, light_map)
    x, y = texel.floor().long().clamp(0, depth.shape[0] - 1).unbind(-1)
    blocker = depth[y, x]
    # Coverage stays explicit so QA can see where the configured map omits a receiver.
    return (blocker == 0) | (receiver_depth - bias <= blocker), inside
