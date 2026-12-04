/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include <pybind11/stl.h>
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("depth_to_normal", [](int width, int height, float fx, float fy,
      const torch::Tensor& view, const torch::Tensor& depth) {
    return depthToNormal(width, height, fx, fy, width / 2.0f, height / 2.0f, view, depth);
  });
  m.def("depth_to_normal_pinhole", &depthToNormal);
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA,
    pybind11::arg("background"),
    pybind11::arg("means3D"),
    pybind11::arg("colors"),
    pybind11::arg("opacity"),
    pybind11::arg("normal"),
    pybind11::arg("albedo"),
    pybind11::arg("roughness"),
    pybind11::arg("metallic"),
    pybind11::arg("scales"),
    pybind11::arg("rotations"),
    pybind11::arg("cov3D_precomp"),
    pybind11::arg("sh"),
    pybind11::arg("campos"),
    pybind11::arg("viewmatrix"),
    pybind11::arg("projmatrix"),
    pybind11::arg("scale_modifier"),
    pybind11::arg("tan_fovx"),
    pybind11::arg("tan_fovy"),
    pybind11::arg("image_height"),
    pybind11::arg("image_width"),
    pybind11::arg("degree"),
    pybind11::arg("prefiltered"),
    pybind11::arg("argmax_depth"),
    pybind11::arg("inference"),
    pybind11::arg("debug"),
    pybind11::arg("near_plane") = 0.2f,
    pybind11::arg("depth_opacity_threshold") = 0.0f,
    pybind11::arg("max_render_weights") = pybind11::none());
  m.def("lite_rasterize_gaussians", &LiteRasterizeGaussiansCUDA,
    pybind11::arg("background"),
    pybind11::arg("means3D"),
    pybind11::arg("colors"),
    pybind11::arg("opacity"),
    pybind11::arg("scales"),
    pybind11::arg("rotations"),
    pybind11::arg("cov3D_precomp"),
    pybind11::arg("sh"),
    pybind11::arg("campos"),
    pybind11::arg("viewmatrix"),
    pybind11::arg("projmatrix"),
    pybind11::arg("scale_modifier"),
    pybind11::arg("tan_fovx"),
    pybind11::arg("tan_fovy"),
    pybind11::arg("image_height"),
    pybind11::arg("image_width"),
    pybind11::arg("degree"),
    pybind11::arg("prefiltered"),
    pybind11::arg("argmax_depth"),
    pybind11::arg("orthographic") = false,
    pybind11::arg("near_plane") = 0.2f,
    pybind11::arg("depth_opacity_threshold") = 0.0f,
    pybind11::arg("blocker_indices") = pybind11::none());
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("mark_visible", &markVisible);
}
