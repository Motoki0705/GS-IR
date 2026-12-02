"""CPU regression for the exact managed geometry checkpoint format."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scene.gaussian_model import GaussianModel
from tennis_s1.inputs import digest, object_id
from tennis_s1.state import load_state, save_state
from utils.general_utils import get_expon_lr_func


class CheckpointTest(unittest.TestCase):
    def test_scheduled_adam_rate_loads_with_weights_only(self):
        model = GaussianModel(3)
        model._xyz = torch.nn.Parameter(torch.ones(1, 3))
        model.optimizer = torch.optim.Adam([{"params": [model._xyz], "name": "xyz", "lr": 0.001}])
        model.xyz_scheduler_args = get_expon_lr_func(0.001, 0.0001, max_steps=20)
        model._xyz.sum().backward()
        model.optimizer.step()
        expected = float(model.xyz_scheduler_args(1))
        self.assertEqual(model.update_learning_rate(1), expected)

        contract = {"stage": "geometry", "capture_ids": ["fixture-0"]}
        payload = {
            "schema": "tennis_s1_checkpoint_v1",
            "stage": "geometry",
            "contract": contract,
            "contract_sha256": object_id(contract),
            "gaussians": model.capture(),
        }
        with TemporaryDirectory(prefix="gsir-checkpoint-") as tmp:
            path = Path(tmp) / "geometry.pt"
            save_state(path, payload)
            self.assertEqual(torch.serialization.get_unsafe_globals_in_checkpoint(path), [])
            reloaded = load_state(path, digest(path), "geometry")

        adam = reloaded["gaussians"][-2]
        self.assertIs(type(adam["param_groups"][0]["lr"]), float)
        self.assertEqual(adam["param_groups"][0]["lr"], expected)
        self.assertEqual(adam["state"][0]["step"].item(), 1)
