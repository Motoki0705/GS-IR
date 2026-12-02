"""CPU checks of the geometric cull used by the orthographic rasterizer."""

from unittest import TestCase

import torch

from tennis_s1.optics import caster_mask


class ShadowColumnTest(TestCase):
    def test_casters_behind_outside_and_with_finite_support(self):
        receivers = torch.tensor([[-1., -2., 0.], [1., -2., 0.], [1., 2., 0.], [-1., 2., 0.]])
        xyz = torch.tensor([[0., 0., 3.], [0., 0., -3.], [6., 0., 3.], [1.15, 0., 3.]])
        scale = torch.tensor([[0.01] * 3, [0.01] * 3, [0.01] * 3, [0.1, 0.01, 0.01]])
        keep = caster_mask(torch.tensor([0., 0., 1.]), receivers, xyz, scale, 1024, 0.04)
        self.assertEqual(keep.tolist(), [True, False, False, True])
