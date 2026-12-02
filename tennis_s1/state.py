"""Atomic checkpoint envelopes with stage, lineage, geometry and RNG checks."""

from hashlib import sha256
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from tennis_s1.inputs import digest, object_id


FROZEN_GEOMETRY = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_normal", "_scaling", "_rotation")


def geometry_id(model):
    key = sha256(str(model.active_sh_degree).encode())
    for name in FROZEN_GEOMETRY:
        tensor = getattr(model, name).detach().contiguous().cpu()
        key.update(str((name, tuple(tensor.shape), str(tensor.dtype))).encode())
        key.update(memoryview(tensor.numpy()).cast("B"))
    return key.hexdigest()


def save_state(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            torch.save(value, file)
            file.flush()
            os.fsync(file.fileno())
            # Publish once. A duplicate job cannot replace an existing checkpoint.
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def load_state(path, sha, stage):
    if not sha or digest(path) != sha:
        raise ValueError(f"{path}: checkpoint hash mismatch")
    # This loader consumes only a caller-pinned local artifact produced by this runner.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != "tennis_s1_checkpoint_v1" or state.get("stage") != stage:
        raise ValueError(f"{path}: expected a {stage} checkpoint")
    if object_id(state["contract"]) != state["contract_sha256"]:
        raise ValueError(f"{path}: invalid checkpoint contract")
    return state


def rng_state():
    kind, values, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, values.tolist(), position, has_gauss, cached_gaussian),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(),
    }


def restore_rng(saved):
    random.setstate(saved["python"])
    kind, values, position, has_gauss, cached_gaussian = saved["numpy"]
    np.random.set_state((kind, np.asarray(values, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(saved["torch_cpu"])
    torch.cuda.set_rng_state(saved["torch_cuda"])


def checkpoint_source(config, stage):
    source = config[stage]
    if source.get("stage") != stage:
        raise ValueError(f"Expected checkpoint reference for {stage}")
    return load_state(source["path"], source["sha256"], stage)


def restore_model(model, state, optimizer_args):
    saved = state["gaussians"]
    parameters = tuple(torch.nn.Parameter(t.cuda()) for t in saved[1:11])
    geometry_metrics = tuple(t.cuda() for t in saved[11:14])
    model.restore((saved[0], *parameters, *geometry_metrics, *saved[14:]), optimizer_args)
    if geometry_id(model) != state["geometry_sha256"]:
        raise ValueError("The checkpoint geometry hash disagrees with its tensors")


def freeze(model):
    for name in FROZEN_GEOMETRY:
        parameter = getattr(model, name)
        parameter.grad = None
        parameter.requires_grad_(False)
