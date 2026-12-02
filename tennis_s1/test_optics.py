"""CPU checks of the geometric cull used by the orthographic rasterizer."""

from unittest import TestCase

import torch

from tennis_s1.optics import caster_mask, weather_box_mask


class ShadowColumnTest(TestCase):
    def test_casters_behind_outside_and_with_finite_support(self):
        receivers = torch.tensor([[-1., -2., 0.], [1., -2., 0.], [1., 2., 0.], [-1., 2., 0.]])
        xyz = torch.tensor([[0., 0., 3.], [0., 0., -3.], [6., 0., 3.], [1.15, 0., 3.]])
        scale = torch.tensor([[0.01] * 3, [0.01] * 3, [0.01] * 3, [0.1, 0.01, 0.01]])
        keep = caster_mask(torch.tensor([0., 0., 1.]), receivers, xyz, scale, 1024, 0.04)
        self.assertEqual(keep.tolist(), [True, False, False, True])

    def test_weather_box_uses_centres_in_metres_with_the_court_transform(self):
        plan = {
            "nht_from_reference_court": [[0, -0.5, 0, 12], [0.5, 0, 0, -5], [0, 0, 0.5, 4], [0, 0, 0, 1]],
            "weather_box": {"reference_court": "court-000", "minimum_m": [-3, -8, 0], "maximum_m": [7, 2, 9.5]},
        }
        xyz = torch.tensor([[12, -1.5, 8.75], [15, -6, 4], [15, -6, 3.99],
                            [15, -6.51, 5], [10.75, -6, 5], [18.0, -6, 5]])
        self.assertEqual(weather_box_mask(xyz, plan).tolist(), [True, True, False, False, False, False])
