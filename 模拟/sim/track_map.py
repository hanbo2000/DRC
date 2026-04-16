from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pybullet as p
from PIL import Image


RED = np.array([255, 0, 0], dtype=np.uint8)
BLUE = np.array([0, 0, 255], dtype=np.uint8)
YELLOW = np.array([255, 255, 0], dtype=np.uint8)
GREEN = np.array([0, 255, 0], dtype=np.uint8)


@dataclass
class TrackMap:
    image_path: Path
    pixels_per_meter: float | None = None
    target_long_edge_m: float = 12.0
    thickness: float = 0.01

    def __post_init__(self) -> None:
        image = Image.open(self.image_path).convert("RGB")
        self.image_np = np.array(image, dtype=np.uint8)
        self.height_px, self.width_px = self.image_np.shape[:2]
        if self.pixels_per_meter is None:
            long_edge_px = float(max(self.width_px, self.height_px))
            self.pixels_per_meter = max(1e-6, long_edge_px / float(self.target_long_edge_m))
        self.width_m = self.width_px / self.pixels_per_meter
        self.height_m = self.height_px / self.pixels_per_meter
        self._mesh_path = self._ensure_textured_plane_mesh()
        self._texture_id: int | None = None
        self.body_id: int | None = None

    def _ensure_textured_plane_mesh(self) -> Path:
        mesh_dir = self.image_path.parent / "_generated"
        mesh_dir.mkdir(parents=True, exist_ok=True)
        ppm_tag = f"{self.pixels_per_meter:.6f}".replace(".", "p")
        mesh_path = mesh_dir / f"plane_{self.width_px}x{self.height_px}_{ppm_tag}.obj"
        if mesh_path.exists():
            return mesh_path

        hw = 0.5 * self.width_m
        hh = 0.5 * self.height_m

        # Single quad on z=0 with full [0,1] UV coverage.
        obj = (
            "o track_plane\n"
            f"v {-hw:.9f} {-hh:.9f} 0.0\n"
            f"v {hw:.9f} {-hh:.9f} 0.0\n"
            f"v {hw:.9f} {hh:.9f} 0.0\n"
            f"v {-hw:.9f} {hh:.9f} 0.0\n"
            "vt 0.0 0.0\n"
            "vt 1.0 0.0\n"
            "vt 1.0 1.0\n"
            "vt 0.0 1.0\n"
            "vn 0.0 0.0 1.0\n"
            "f 1/1/1 2/2/1 3/3/1\n"
            "f 1/1/1 3/3/1 4/4/1\n"
        )
        mesh_path.write_text(obj, encoding="utf-8")
        return mesh_path

    def pixel_to_world(self, u: float, v: float) -> tuple[float, float]:
        x = (u - 0.5 * self.width_px) / self.pixels_per_meter
        y = (0.5 * self.height_px - v) / self.pixels_per_meter
        return float(x), float(y)

    def world_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        u = x * self.pixels_per_meter + 0.5 * self.width_px
        v = 0.5 * self.height_px - y * self.pixels_per_meter
        return float(u), float(v)

    def load_into_sim(self, client_id: int) -> int:
        half_extents = [0.5 * self.width_m, 0.5 * self.height_m, 0.5 * self.thickness]
        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=client_id,
        )
        vis = p.createVisualShape(
            p.GEOM_MESH,
            fileName=str(self._mesh_path),
            rgbaColor=[1.0, 1.0, 1.0, 1.0],
            specularColor=[0.02, 0.02, 0.02],
            physicsClientId=client_id,
        )
        body_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[0.0, 0.0, -0.5 * self.thickness],
            physicsClientId=client_id,
        )

        self._texture_id = p.loadTexture(str(self.image_path), physicsClientId=client_id)
        p.changeVisualShape(body_id, -1, textureUniqueId=self._texture_id, physicsClientId=client_id)

        self.body_id = body_id
        return body_id

    def detect_start_pose(
        self,
        car_z: float = 0.08,
        use_track_center_hint: bool = True,
    ) -> Tuple[float, float, float]:
        start_mask = np.all(self.image_np == RED, axis=-1)
        ys, xs = np.where(start_mask)
        if xs.size < 2:
            return 0.0, 0.0, 0.0

        start_center_px = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)

        points = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        centered = points - points.mean(axis=0, keepdims=True)
        cov = centered.T @ centered / max(points.shape[0] - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        tangent = eigvecs[:, int(np.argmax(eigvals))]
        tangent /= np.linalg.norm(tangent) + 1e-12

        normal_1 = np.array([-tangent[1], tangent[0]])
        normal_2 = -normal_1

        if use_track_center_hint:
            track_mask = (
                np.all(self.image_np == BLUE, axis=-1)
                | np.all(self.image_np == YELLOW, axis=-1)
                | np.all(self.image_np == GREEN, axis=-1)
            )
            ty, tx = np.where(track_mask)
            if tx.size > 0:
                center = np.array([float(tx.mean()), float(ty.mean())], dtype=np.float64)
                to_center = center - start_center_px
                heading_vec = normal_1 if float(np.dot(to_center, normal_1)) >= 0.0 else normal_2
            else:
                heading_vec = normal_1
        else:
            heading_vec = normal_1

        x, y = self.pixel_to_world(start_center_px[0], start_center_px[1])
        heading_world = np.array([heading_vec[0], -heading_vec[1]], dtype=np.float64)
        yaw = math.atan2(float(heading_world[1]), float(heading_world[0]))
        return x, y, yaw
