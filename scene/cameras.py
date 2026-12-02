#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
from typing import Optional

import numpy as np
import torch
from torch import nn

from utils.graphics_utils import getProjectionMatrix, getWorld2View2


class Camera(nn.Module):
    def __init__(
        self,
        colmap_id: int,
        R: np.ndarray,
        T: np.ndarray,
        FoVx: float,
        FoVy: float,
        image: Optional[torch.Tensor],
        image_name: str,
        uid: int,
        gt_alpha_mask: Optional[torch.Tensor] = None,
        trans: np.ndarray = np.array([0.0, 0.0, 0.0]),
        scale: float = 1.0,
        data_device: str = "cuda",
        K: Optional[np.ndarray] = None,
        image_size: Optional[tuple] = None,
    ) -> None:
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")

        self.original_image = image.clamp(0.0, 1.0).to(self.data_device) if image is not None else None
        self.image_width, self.image_height = image_size or (image.shape[2], image.shape[1])
        self.K = K
        if K is not None and (scale != 1.0 or np.any(trans)):
            raise ValueError("Exact pinhole cameras must use the supplied world coordinates")

        # NOTE: OOM in develop machine, do not put them on GPU
        if gt_alpha_mask is not None:
            self.gt_alpha_mask = gt_alpha_mask
        else:
            self.gt_alpha_mask = (
                torch.ones((1, self.image_height, self.image_width)) if K is None else None
            )
        # if gt_alpha_mask is not None:
        #     self.original_image *= gt_alpha_mask.to(self.data_device)
        # else:
        #     self.original_image *= torch.ones(
        #         (1, self.image_height, self.image_width), device=self.data_device
        #     )

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = (
            torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        )
        projection = getProjectionMatrix(
            znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy
        )
        if K is not None:
            projection[0, 0] = 2 * K[0, 0] / self.image_width
            projection[1, 1] = 2 * K[1, 1] / self.image_height
            # The CUDA rasterizer maps NDC endpoints to the outer pixel edges.
            projection[0, 2] = 2 * (K[0, 2] + 0.5) / self.image_width - 1
            projection[1, 2] = 2 * (K[1, 2] + 0.5) / self.image_height - 1
        self.projection_matrix = projection.T.cuda()
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]


    def pinhole_rays(self) -> torch.Tensor:
        """World-space ray vectors per unit of camera z-depth."""
        if self.K is None:
            raise ValueError("A complete pinhole K is required")
        y, x = torch.meshgrid(
            torch.arange(self.image_height, device=self.world_view_transform.device, dtype=torch.float32),
            torch.arange(self.image_width, device=self.world_view_transform.device, dtype=torch.float32),
            indexing="ij",
        )
        K = self.K
        rays = torch.stack(((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], torch.ones_like(x)), -1)
        # The stored matrix is the transpose of the world-to-camera matrix.
        return rays @ self.world_view_transform[:3, :3].T


class MiniCam:
    def __init__(
        self,
        width: int,
        height: int,
        fovy: float,
        fovx: float,
        znear: float,
        zfar: float,
        world_view_transform: torch.Tensor,
        full_proj_transform: torch.Tensor,
    ) -> None:
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]
