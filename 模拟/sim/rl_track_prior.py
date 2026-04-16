from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .track_map import TrackMap


def _hex_to_rgb(color_hex: str) -> tuple[int, int, int]:
    c = color_hex.strip().lstrip("#")
    if len(c) != 6:
        raise ValueError(f"Invalid hex color: {color_hex}")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def _color_tag(color_hex: str) -> str | None:
    rgb = np.array(_hex_to_rgb(color_hex), dtype=np.float64)
    targets = {
        "red": np.array([255.0, 0.0, 0.0], dtype=np.float64),
        "green": np.array([0.0, 255.0, 0.0], dtype=np.float64),
        "yellow": np.array([255.0, 255.0, 0.0], dtype=np.float64),
        "blue": np.array([0.0, 0.0, 255.0], dtype=np.float64),
    }
    best_name = None
    best_dist = float("inf")
    for name, tgt in targets.items():
        d = float(np.linalg.norm(rgb - tgt))
        if d < best_dist:
            best_name = name
            best_dist = d
    if best_dist <= 40.0:
        return best_name
    return None


def _deduplicate_points(points: np.ndarray, min_step: float = 1e-3) -> np.ndarray:
    if points.size == 0:
        return points.reshape(0, 2)
    kept = [points[0]]
    for i in range(1, points.shape[0]):
        if float(np.linalg.norm(points[i] - kept[-1])) >= min_step:
            kept.append(points[i])
    return np.asarray(kept, dtype=np.float64)


def _moving_average(points: np.ndarray, window: int = 5) -> np.ndarray:
    if points.shape[0] < max(3, window):
        return points
    k = int(max(3, window))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    x = np.pad(points[:, 0], (pad, pad), mode="edge")
    y = np.pad(points[:, 1], (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float64) / float(k)
    sx = np.convolve(x, kernel, mode="valid")
    sy = np.convolve(y, kernel, mode="valid")
    return np.stack([sx, sy], axis=1)


def _expand_fit_segment(segment: dict[str, Any]) -> np.ndarray:
    start = segment.get("start", {})
    end = segment.get("end", {})
    equation = segment.get("equation", {})
    model = str(equation.get("model", "linear")).lower()
    dependent = str(equation.get("dependent", "y")).lower()
    coeffs = [float(v) for v in equation.get("coefficients", [])]
    sample_count = int(max(2, min(256, segment.get("sample_count", 32))))

    x0, y0 = float(start.get("x", 0.0)), float(start.get("y", 0.0))
    x1, y1 = float(end.get("x", x0)), float(end.get("y", y0))

    def eval_model(v: np.ndarray) -> np.ndarray:
        if model == "quadratic" and len(coeffs) >= 3:
            a, b, c = coeffs[:3]
            return a * v * v + b * v + c
        if len(coeffs) >= 2:
            a, b = coeffs[:2]
            return a * v + b
        return np.zeros_like(v)

    if dependent == "x":
        ys = np.linspace(y0, y1, sample_count, dtype=np.float64)
        xs = eval_model(ys)
    else:
        xs = np.linspace(x0, x1, sample_count, dtype=np.float64)
        ys = eval_model(xs)
    return np.stack([xs, ys], axis=1)


def _parse_stroke_points(stroke_obj: dict[str, Any]) -> np.ndarray:
    if "points" in stroke_obj:
        pts = stroke_obj.get("points", [])
        arr = np.asarray([[float(p["x"]), float(p["y"])] for p in pts], dtype=np.float64)
        return _deduplicate_points(arr)

    all_pts: list[np.ndarray] = []
    for seg in stroke_obj.get("segments", []):
        t = str(seg.get("type", "polyline")).lower()
        if t == "polyline":
            pts = seg.get("points", [])
            if pts:
                arr = np.asarray([[float(p["x"]), float(p["y"])] for p in pts], dtype=np.float64)
            else:
                arr = np.zeros((0, 2), dtype=np.float64)
        elif t == "fit":
            arr = _expand_fit_segment(seg)
        else:
            arr = np.zeros((0, 2), dtype=np.float64)
        if arr.shape[0] > 0:
            all_pts.append(arr)

    if not all_pts:
        return np.zeros((0, 2), dtype=np.float64)
    cat = np.concatenate(all_pts, axis=0)
    return _deduplicate_points(cat)


@dataclass
class TrackProjection:
    s: float
    progress: float
    cte_m: float
    heading_ref: float
    heading_error: float
    idx: int


class JsonTrackPrior:
    def __init__(self, json_path: Path, track_map: TrackMap) -> None:
        self.json_path = Path(json_path)
        self.track_map = track_map
        self.left_px = np.zeros((0, 2), dtype=np.float64)
        self.right_px = np.zeros((0, 2), dtype=np.float64)
        self.start_px: np.ndarray | None = None
        self.finish_px: np.ndarray | None = None

        payload = {}
        if self.json_path.exists():
            with self.json_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)

        self._parse_payload(payload)
        self._fallback_from_map_image_if_needed()
        self.centerline_px = self._build_centerline_px()
        self.centerline_world = self._to_world(self.centerline_px)
        self.centerline_world = _deduplicate_points(self.centerline_world, min_step=1e-4)
        if self.centerline_world.shape[0] < 2:
            raise RuntimeError("Centerline build failed: need at least 2 points.")

        diffs = np.diff(self.centerline_world, axis=0)
        seg_len = np.linalg.norm(diffs, axis=1)
        self.arc = np.concatenate([[0.0], np.cumsum(seg_len)])
        self.track_length_m = float(max(1e-6, self.arc[-1]))

        headings = np.zeros(self.centerline_world.shape[0], dtype=np.float64)
        headings[:-1] = np.arctan2(diffs[:, 1], diffs[:, 0])
        headings[-1] = headings[-2] if headings.shape[0] >= 2 else 0.0
        self.headings = headings

        self.start_world = self._point_px_to_world(self.start_px) if self.start_px is not None else self.centerline_world[0]
        self.finish_world = self._point_px_to_world(self.finish_px) if self.finish_px is not None else self.centerline_world[-1]
        self.finish_radius_m = max(0.25, 0.33 * self.estimate_half_width_m())
        self.closed_loop = bool(
            np.linalg.norm(self.centerline_world[0] - self.centerline_world[-1]) < max(0.35, self.estimate_half_width_m())
        )

    def _parse_payload(self, payload: dict[str, Any]) -> None:
        left_sets: list[np.ndarray] = []
        right_sets: list[np.ndarray] = []
        red_sets: list[np.ndarray] = []
        green_sets: list[np.ndarray] = []

        for stroke in payload.get("strokes", []):
            color_hex = str(stroke.get("color", "")).lower()
            tag = _color_tag(color_hex)
            pts = _parse_stroke_points(stroke)
            if pts.shape[0] == 0:
                continue
            if tag == "yellow":
                left_sets.append(pts)
            elif tag == "blue":
                right_sets.append(pts)
            elif tag == "red":
                red_sets.append(pts)
            elif tag == "green":
                green_sets.append(pts)

        if left_sets:
            # Prefer longest yellow stroke as ordered left boundary.
            left_sets.sort(key=lambda a: a.shape[0], reverse=True)
            self.left_px = left_sets[0]
        if right_sets:
            self.right_px = np.concatenate(right_sets, axis=0)
        if red_sets:
            red_cat = np.concatenate(red_sets, axis=0)
            self.start_px = red_cat.mean(axis=0)
        if green_sets:
            green_cat = np.concatenate(green_sets, axis=0)
            self.finish_px = green_cat.mean(axis=0)

    def _fallback_from_map_image_if_needed(self) -> None:
        img = self.track_map.image_np
        if self.left_px.shape[0] < 4:
            mask = np.all(img == np.array([255, 255, 0], dtype=np.uint8), axis=-1)
            ys, xs = np.where(mask)
            if xs.size > 0:
                self.left_px = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        if self.right_px.shape[0] < 4:
            mask = np.all(img == np.array([0, 0, 255], dtype=np.uint8), axis=-1)
            ys, xs = np.where(mask)
            if xs.size > 0:
                self.right_px = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        if self.start_px is None:
            mask = np.all(img == np.array([255, 0, 0], dtype=np.uint8), axis=-1)
            ys, xs = np.where(mask)
            if xs.size > 0:
                self.start_px = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)
        if self.finish_px is None:
            mask = np.all(img == np.array([0, 255, 0], dtype=np.uint8), axis=-1)
            ys, xs = np.where(mask)
            if xs.size > 0:
                self.finish_px = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)

    def _build_centerline_px(self) -> np.ndarray:
        if self.left_px.shape[0] == 0 and self.right_px.shape[0] == 0:
            raise RuntimeError("No lane edge points found in JSON/image.")

        if self.left_px.shape[0] == 0:
            center = self.right_px.copy()
        elif self.right_px.shape[0] == 0:
            center = self.left_px.copy()
        else:
            right = self.right_px.astype(np.float64)
            centers = np.zeros_like(self.left_px, dtype=np.float64)
            for i, p in enumerate(self.left_px):
                d2 = np.sum((right - p) ** 2, axis=1)
                j = int(np.argmin(d2))
                centers[i] = 0.5 * (p + right[j])
            center = centers

        center = _moving_average(center, window=7)
        center = _deduplicate_points(center, min_step=0.25)
        if self.start_px is not None and center.shape[0] > 2:
            d2 = np.sum((center - self.start_px.reshape(1, 2)) ** 2, axis=1)
            k = int(np.argmin(d2))
            center = np.concatenate([center[k:], center[:k]], axis=0)
        return center

    def _point_px_to_world(self, pt: np.ndarray) -> np.ndarray:
        x, y = self.track_map.pixel_to_world(float(pt[0]), float(pt[1]))
        return np.array([x, y], dtype=np.float64)

    def _to_world(self, points_px: np.ndarray) -> np.ndarray:
        world = np.zeros_like(points_px, dtype=np.float64)
        for i in range(points_px.shape[0]):
            world[i] = self._point_px_to_world(points_px[i])
        return world

    def estimate_half_width_m(self) -> float:
        if self.left_px.shape[0] == 0 or self.right_px.shape[0] == 0:
            return 0.45
        right = self.right_px.astype(np.float64)
        sample_step = max(1, self.left_px.shape[0] // 600)
        dists = []
        for p in self.left_px[::sample_step]:
            d2 = np.sum((right - p) ** 2, axis=1)
            dists.append(math.sqrt(float(np.min(d2))))
        lane_width_px = float(np.median(np.asarray(dists, dtype=np.float64)))
        lane_width_m = lane_width_px / float(self.track_map.pixels_per_meter)
        return float(max(0.18, 0.5 * lane_width_m))

    def project(self, x: float, y: float, yaw: float) -> TrackProjection:
        pos = np.array([float(x), float(y)], dtype=np.float64)
        diff = self.centerline_world - pos.reshape(1, 2)
        d2 = np.sum(diff * diff, axis=1)
        idx = int(np.argmin(d2))
        nearest = self.centerline_world[idx]

        heading_ref = float(self.headings[idx])
        nx = -math.sin(heading_ref)
        ny = math.cos(heading_ref)
        cte_m = float((pos[0] - nearest[0]) * nx + (pos[1] - nearest[1]) * ny)
        heading_error = float(math.atan2(math.sin(yaw - heading_ref), math.cos(yaw - heading_ref)))

        s = float(self.arc[idx])
        progress = float(np.clip(s / max(1e-6, self.track_length_m), 0.0, 1.0))
        return TrackProjection(
            s=s,
            progress=progress,
            cte_m=cte_m,
            heading_ref=heading_ref,
            heading_error=heading_error,
            idx=idx,
        )

    def delta_s(self, prev_s: float, now_s: float) -> float:
        ds = float(now_s - prev_s)
        if self.closed_loop:
            half = 0.5 * self.track_length_m
            if ds > half:
                ds -= self.track_length_m
            elif ds < -half:
                ds += self.track_length_m
        return ds

    def is_inside_map_bounds(self, x: float, y: float, margin_m: float = 0.03) -> bool:
        half_w = 0.5 * self.track_map.width_m
        half_h = 0.5 * self.track_map.height_m
        return (-half_w + margin_m <= x <= half_w - margin_m) and (-half_h + margin_m <= y <= half_h - margin_m)

    def reached_finish(
        self,
        x: float,
        y: float,
        progress: float,
        traveled_m: float | None = None,
    ) -> bool:
        target = self.finish_world
        dist = float(np.linalg.norm(np.array([x, y], dtype=np.float64) - target))
        if self.closed_loop:
            if traveled_m is not None and traveled_m < 0.75 * self.track_length_m:
                return False
            return dist <= self.finish_radius_m
        return dist <= self.finish_radius_m and progress >= 0.75
