"""CPU checks for the angular diffuse integral and directional shadow weighting."""

import math
import unittest

import torch

from tennis_s1.floor_irradiance import direct_irradiance, floor_shadow_casters, irradiance_basis
from tennis_s1.shadow_v2 import FLOATING, NET_POST, PERIMETER, SELF_SHADOW, TALL


class FloorIrradianceTest(unittest.TestCase):
    def test_filtered_direct_casters_use_the_v2_classes_inside_the_same_weather_box(self):
        court = {
            "nht_from_reference_court": torch.eye(4).tolist(),
            "playable_half_extent_m": [5.0, 10.0],
            "net": {"post_x_m": 6.0},
            "weather_box": {
                "reference_court": "court-000",
                "minimum_m": [-8.0, -13.0, -0.2],
                "maximum_m": [8.0, 13.0, 9.5],
            },
        }
        points = torch.tensor([
            [0, 2, 0.2], [0, 2, 1.2], [0, 2, 5.0],
            [6.1, 0.1, 1.07], [5.51, 2, 0.2], [0, 2, 9.51],
        ])
        default, no_class = floor_shadow_casters(points, court, "weather_box")
        self.assertEqual(default.tolist(), [True, True, True, True, True, False])
        self.assertIsNone(no_class)
        actual, classes = floor_shadow_casters(points, court, "v2_real")
        self.assertEqual(actual.tolist(), [False, False, True, True, True, False])
        self.assertEqual(classes.tolist(), [SELF_SHADOW, FLOATING, TALL, NET_POST, PERIMETER, TALL])

    def test_environment_radiance_is_weighted_by_solid_angle_and_receiver_cosine(self):
        normal = torch.tensor([0., 0., 1.])
        directions = torch.tensor([[0., 0., 1.], [0., 0., -1.], [0.8, 0., 0.6]])
        solid_angles = torch.tensor([[0.25], [0.5], [0.75]])
        radiance = torch.tensor([[2., 4., 8.], [900., 900., 900.], [1., 2., 3.]])
        coefficients = torch.zeros(16)
        coefficients[0] = math.sqrt(4 * math.pi)

        irradiance = coefficients @ (irradiance_basis(directions, solid_angles, normal).T @ radiance)

        torch.testing.assert_close(irradiance, 0.25 * radiance[0] + 0.75 * 0.6 * radiance[2])

    def test_cast_shadow_transmits_only_visible_disk_samples(self):
        points = torch.tensor([[-0.5, 0., 0.5], [0.5, 0., 0.5], [1.1, 0., 0.5]])
        normal = torch.tensor([0., 0., 1.])
        directions = torch.tensor([[0., 0., 1.], [0.8, 0., 0.6]])
        strengths = torch.tensor([2., 4.])
        identity = torch.eye(4)
        maps = [
            (identity, identity, torch.tensor([[0., 0.], [0.25, 0.]])),
            (identity, identity, torch.tensor([[0., 0.], [0., 0.25]])),
        ]

        energy, visibility, covered = direct_irradiance(points, normal, directions, strengths, maps, 0.01)

        torch.testing.assert_close(energy, torch.tensor([2.4, 2., 0.]))
        torch.testing.assert_close(visibility, torch.tensor([2 / 3, 1 / 3, 0.]))
        assert covered.tolist() == [True, True, False]
