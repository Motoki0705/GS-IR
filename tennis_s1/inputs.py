"""Read the fixed COLMAP and synthetic camera exports without reorienting the world."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from scene.cameras import Camera
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat


def digest(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_json(path, schema):
    value = json.loads(Path(path).read_text())
    if value.get("schema") != schema:
        raise ValueError(f"{path}: expected {schema}")
    return value


def object_id(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch("[A-Za-z0-9_-]+", value):
        raise ValueError(f"Invalid ID: {value!r}")
    return value


@dataclass(frozen=True)
class Pinhole:
    id: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int
    image: Path | None = None

    def __post_init__(self):
        if (
            self.K.shape != (3, 3)
            or not np.isfinite(self.K).all()
            or not np.array_equal(self.K[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1])
            or min(self.K[0, 0], self.K[1, 1]) <= 0
            or not all(isinstance(n, int) and n > 0 for n in (self.width, self.height))
            or self.R.shape != (3, 3)
            or not np.allclose(self.R @ self.R.T, np.eye(3), rtol=0, atol=1e-6)
            or not np.isclose(np.linalg.det(self.R), 1, rtol=0, atol=1e-6)
            or self.t.shape != (3,)
            or not np.isfinite(self.t).all()
        ):
            raise ValueError(f"{self.id}: invalid OpenCV pinhole camera")

    def camera(self, long_side=None):
        width, height = self.width, self.height
        K = self.K.copy()
        if long_side is not None:
            scale = long_side / max(width, height)
            width, height = round(width * scale), round(height * scale)
            sx, sy = width / self.width, height / self.height
            K = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ K
        image = None
        if self.image is not None:
            with Image.open(self.image) as source:
                if source.size != (self.width, self.height) or source.mode != "RGB":
                    raise ValueError(f"{self.image}: expected an RGB image with the frozen dimensions")
                if (width, height) != source.size:
                    source = source.resize((width, height), Image.Resampling.BILINEAR)
                image = torch.from_numpy(np.array(source)).permute(2, 0, 1).float() / 255
        return Camera(
            colmap_id=0, R=self.R.T, T=self.t,
            FoVx=2 * math.atan(width / (2 * K[0, 0])),
            FoVy=2 * math.atan(height / (2 * K[1, 1])),
            image=image, image_name=self.id, uid=0, data_device="cpu", K=K, image_size=(width, height),
        )


def captured_cameras(scene):
    rows = read_json(scene / "captured-splits.json", "court_weather_sun_captured_splits_v1")["images"]
    sparse = scene / "sparse/0"
    intrinsics = read_intrinsics_text(sparse / "cameras.txt")
    extrinsics = read_extrinsics_text(sparse / "images.txt")
    result = {"train": {}, "validation": {}}
    ids = set()
    image_ids = set()
    for row in rows:
        key, i = safe_id(row["camera_id"]), row["colmap_image_id"]
        ext = extrinsics[i]
        intr = intrinsics[ext.camera_id]
        if (
            key in ids or i in image_ids or row["image"] != ext.name or Path(ext.name).name != ext.name
            or row["split"] not in result or intr.model != "PINHOLE"
        ):
            raise ValueError(f"{key}: the COLMAP capture and split export disagree")
        ids.add(key)
        image_ids.add(i)
        fx, fy, cx, cy = intr.params
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        result[row["split"]][key] = Pinhole(
            key, K, qvec2rotmat(ext.qvec), ext.tvec, intr.width, intr.height, scene / "images" / ext.name
        )
    if image_ids != set(extrinsics) or not all(result.values()):
        raise ValueError("The capture split must cover every registered image exactly once")
    centers = np.stack([-c.R.T @ c.t for c in result["train"].values()])
    radius = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)
    if radius <= 0:
        raise ValueError("Training cameras lack a spatial extent")
    return result, radius


def synthetic_cameras(scene, split):
    source = read_json(scene / "cameras" / f"{split}.json", "court_weather_sun_cameras_v1")
    if source["split"] != split:
        raise ValueError(f"Synthetic split does not match {split}")
    cameras = {}
    for row in source["cameras"]:
        key = safe_id(row["base_sample_id"])
        if key in cameras:
            raise ValueError(f"Duplicate base_sample_id {key}")
        cameras[key] = Pinhole(
            key, np.array(row["K"]), np.array(row["R_w2c"]), np.array(row["t_w2c"]), row["width"], row["height"]
        )
    return cameras
