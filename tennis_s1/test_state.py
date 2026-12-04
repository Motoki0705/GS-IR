"""CPU regression for the exact managed geometry checkpoint format."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scene.gaussian_model import GaussianModel
from tennis_s1.fit import check_resume
from tennis_s1.fixture import rendered_covariance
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

    def test_geometry_benchmark_extension_requires_the_original_training_contract(self):
        runtime = "9" * 64
        config = {
            "runtime_lock_sha256": runtime, "mode": "benchmark", "seed": 42,
            "schedule": {"geometry_steps": 30000, "material_steps": 10000},
            "benchmark_limits": {"geometry": 2000, "material": 200},
        }
        contract = {"stage": "geometry", "config": config, "capture_ids": ["frame-0", "frame-3"]}
        saved = {"contract_sha256": object_id(contract), "iteration": 2000}
        current = {**contract, "config": {
            **config, "runtime_lock_sha256": "3" * 64, "benchmark_limits": {"geometry": 7000, "material": 200},
        }}
        with TemporaryDirectory(prefix="gsir-extension-") as tmp:
            path = Path(tmp) / "request.json"
            path.write_text(json.dumps({
                "schema": "tennis_s1_request_v1", "stage": "geometry", "config": config, "stop_after_step": 2000,
            }))
            extension = {
                "request": {"path": str(path), "sha256": digest(path)},
                "runtime": {"sha256": runtime},
            }
            check_resume(saved, current, extension)
            with self.assertRaisesRegex(ValueError, "training option"):
                check_resume(saved, {**current, "config": {**current["config"], "seed": 43}}, extension)
            with self.assertRaisesRegex(ValueError, "capture order"):
                check_resume(saved, {**current, "capture_ids": ["frame-3", "frame-0"]}, extension)
            with self.assertRaisesRegex(ValueError, "completed prior benchmark"):
                check_resume({**saved, "iteration": 1900}, current, extension)

    def test_completed_benchmark_preserves_training_when_promoted_to_production(self):
        config = {
            "runtime_lock_sha256": "9" * 64, "mode": "production", "seed": 42,
            "schedule": {"geometry_steps": 30000, "material_steps": 10000},
            "bake": {"bound": 3.0, "resolution": 64, "cubemap_px": 256, "sh_height": 256},
        }
        current = {"stage": "geometry", "config": config, "capture_ids": ["frame-0", "frame-3"]}
        old = {
            **config, "mode": "benchmark", "runtime_lock_sha256": "5" * 64,
            "benchmark_limits": {"geometry": 7000, "material": 200},
            "bake": {"bound": 3.0, "resolution": 4, "cubemap_px": 32, "sh_height": 32},
        }
        saved = {"contract_sha256": object_id({**current, "config": old}), "iteration": 7000}
        with TemporaryDirectory(prefix="gsir-production-resume-") as tmp:
            path = Path(tmp) / "request.json"
            path.write_text(json.dumps({
                "schema": "tennis_s1_request_v1", "stage": "geometry", "config": old, "stop_after_step": 7000,
            }))
            extension = {
                "request": {"path": str(path), "sha256": digest(path)},
                "runtime": {"sha256": old["runtime_lock_sha256"]},
            }
            check_resume(saved, current, extension)
            for key, value in (("seed", 43), ("bake", {**config["bake"], "bound": 4.0})):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "training option"):
                    check_resume(saved, {**current, "config": {**config, key: value}}, extension)
            with self.assertRaisesRegex(ValueError, "capture order"):
                check_resume(saved, {**current, "capture_ids": ["frame-3", "frame-0"]}, extension)
            with self.assertRaisesRegex(ValueError, "completed prior benchmark"):
                check_resume({**saved, "iteration": 6999}, current, extension)

    def test_world_covariance_distinguishes_physical_shape_changes(self):
        scales = torch.tensor([[0.04, 0.04, 0.04], [0.07, 0.04, 0.03]]).log()
        identity = torch.tensor([[1.0, 0, 0, 0]]).repeat(2, 1)
        quarter_turn = torch.tensor([[1.0, 0, 0, 1.0]]).repeat(2, 1)
        before = rendered_covariance((None,) * 4 + (scales, identity))
        after = rendered_covariance((None,) * 4 + (scales, quarter_turn))
        np.testing.assert_allclose(before[0], after[0], atol=1e-12)
        np.testing.assert_allclose(after[1].diagonal(), [0.04**2, 0.07**2, 0.03**2], rtol=1e-6)
        self.assertFalse(np.allclose(before[1], after[1]))
