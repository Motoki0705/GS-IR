"""Independent boundary cases for applying the court shadow v2 rule."""

import unittest

import torch

from tennis_s1.optics import visible, with_floor_depth_bias
from tennis_s1.shadow_v2 import FLOATING, NET_POST, PERIMETER, SELF_SHADOW, TALL, caster_classes, summarize_post


class ShadowV2Test(unittest.TestCase):
    def test_court_boundaries_and_real_occluder_precedence(self):
        plan = {"playable_half_extent_m": (5.0, 10.0), "net": {"post_x_m": 6.0}}
        points = torch.tensor([
            [0, 2, 0.299],
            [0, 2, 0.300],
            [0, 2, 5.000],
            [5.5, 4, 0.01],
            [5.51, 4, 0.01],
            [5.40, 10.40, 0.01],
            [6.20, 0.20, 1.06],
            [6.23, 0.23, 1.06],
            [0, 0, 8.0],
        ], dtype=torch.float64)
        self.assertEqual(caster_classes(points, plan).tolist(), [
            SELF_SHADOW, FLOATING, TALL, SELF_SHADOW, PERIMETER, PERIMETER, NET_POST, PERIMETER, TALL,
        ])

    def test_post_shadow_must_end_near_expected_length(self):
        profile = {
            "net_x_m": -6.399, "offset_range_m": [-0.1, 0.5], "expected_length_m": 0.3,
            "visibility": [1, 0, 0, 0, 0, 1, 1], "covered": [True] * 7, "shadow_unit_xy": [0, -1],
        }
        self.assertTrue(summarize_post([profile], 6.399, 0.05)["pass"])
        profile["visibility"] = [1, 0, 0, 0, 0, 0, 0]
        self.assertFalse(summarize_post([profile], 6.399, 0.05)["pass"])

    def test_depth_bias_includes_floor_slope_and_preserves_empty_texels(self):
        view, projection = torch.eye(4), torch.eye(4)
        projection[1, 1] = 2.0
        projection[2, 2] = 0.1
        depth = torch.zeros((4, 4))
        depth[2, 2] = 2
        light_map = (view, projection, depth)
        floor_normal = torch.tensor([1.0, 1.0, 1.0])
        self.assertIs(with_floor_depth_bias(light_map, floor_normal, 0), light_map)
        biased_map = with_floor_depth_bias(light_map, floor_normal, 2)
        expected = depth.clone()
        expected[2, 2] = 4
        torch.testing.assert_close(biased_map[2], expected)
        points = torch.tensor([[0., 0., 3.], [0., 0., 4.5], [-0.5, 0., 5.]])
        self.assertEqual(visible(points, biased_map, 0)[0].tolist(), [True, False, True])
