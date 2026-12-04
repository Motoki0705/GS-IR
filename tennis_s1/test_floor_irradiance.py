"""CPU checks for the angular diffuse integral and directional shadow weighting."""

import math
import unittest

import torch

from tennis_s1.floor_irradiance import direct_irradiance, irradiance_basis


class FloorIrradianceTest(unittest.TestCase):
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
