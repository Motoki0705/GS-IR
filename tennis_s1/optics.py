"""GS-IR lite rasterization for first supported depth and orthographic sun visibility."""

from itertools import product
from math import isfinite

import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import _C


OPACITY_THRESHOLD = 0.5


def field(model):
    return (model.get_xyz, model.get_opacity, model.get_scaling, model.get_rotation)


def lite_depth(gaussians, w2c, projection, size, tan, near, *, orthographic=False):
    xyz, opacity, scale, rotation = gaussians
    if not len(xyz):
        return torch.zeros((size, size), device=w2c.device)
    view = w2c.T.contiguous()
    empty = xyz.new_empty(0)
    result = _C.lite_rasterize_gaussians(
        xyz.new_zeros(3), xyz, xyz.new_zeros((len(xyz), 3)), opacity, scale, rotation, empty, empty,
        torch.linalg.solve(w2c[:3, :3], -w2c[:3, 3]),
        view, (view @ projection.T).contiguous(), 1.0, tan[0], tan[1], size, size, 0, False, False,
        orthographic, near, OPACITY_THRESHOLD,
    )
    return result[-1][0]


def light_view(direction, receivers, gaussians, padding):
    """Fit the receiver footprint in XY and start z in front of the outermost caster."""

    direction = F.normalize(direction, dim=0)
    forward = -direction
    reference = torch.eye(3, device=direction.device)[forward.abs().argmin()]
    right = F.normalize(torch.linalg.cross(reference, forward), dim=0)
    down = torch.linalg.cross(forward, right)
    rotation = torch.stack((right, down, forward))
    footprint = receivers @ rotation.T
    pad = float(padding)
    if not isfinite(pad) or pad <= 0:
        raise ValueError("Positive shadow-map padding is required")
    low, high = footprint[:, :2].amin(0) - pad, footprint[:, :2].amax(0) + pad
    half = (high - low) * 0.5
    xyz, _, scales, _ = gaussians
    caster_z = xyz @ forward
    support = scales.amax(1) * 3
    start_z = torch.minimum((caster_z - support).amin(), footprint[:, 2].amin()) - pad
    end_z = torch.maximum((caster_z + support).amax(), footprint[:, 2].amax()) + pad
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


def shadow_map(direction, receivers, gaussians, size, padding):
    w2c, projection, half = light_view(direction, receivers, gaussians, padding)
    depth = lite_depth(
        gaussians, w2c, projection, size, half.tolist(), 0.0, orthographic=True
    )
    return w2c, projection, depth


def visible(points, light_map, bias):
    w2c, projection, depth = light_map
    local = points @ w2c[:3, :3].T + w2c[:3, 3]
    xy = local[..., :2] * projection.diag()[:2]
    pixel = ((xy + 1) * (depth.shape[0] / 2)).floor().long()
    inside = (xy.abs() < 1).all(-1) & (local[..., 2] > 0) & (local[..., 2] * projection[2, 2] < 1)
    x, y = pixel.clamp(0, depth.shape[0] - 1).unbind(-1)
    blocker = depth[y, x]
    # Coverage stays explicit so QA can see where the configured map omits a receiver.
    return (blocker == 0) | (local[..., 2] - bias <= blocker), inside
