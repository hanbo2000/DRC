from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .diff_drive_car import VehicleCommand


@dataclass
class LaneDetectConfig:
    yellow_lower_hsv: tuple[int, int, int] = (15, 80, 80)
    yellow_upper_hsv: tuple[int, int, int] = (45, 255, 255)
    blue_lower_hsv: tuple[int, int, int] = (90, 80, 80)
    blue_upper_hsv: tuple[int, int, int] = (135, 255, 255)
    roi_top_ratio: float = 0.45
    roi_bottom_ratio: float = 0.97
    sample_rows: int = 9
    min_row_pixels: int = 12
    min_lane_width_px: float = 30.0


@dataclass
class PdConfig:
    max_speed: float = 0.75
    min_speed: float = 0.25
    lost_speed: float = 0.20
    kp: float = 1.9
    kd: float = 0.30
    max_wz: float = 2.4
    speed_error_gain: float = 0.35
    turn_slowdown_gain: float = 0.65
    turn_slowdown_wz_ref: float = 1.2
    lookahead_slowdown_gain: float = 0.55
    lookahead_ref: float = 0.30
    lookahead_steer_gain: float = 1.10
    speed_smooth_alpha: float = 0.35
    max_accel: float = 3.5
    max_decel: float = 6.0
    cruise_speed_ratio: float = 0.95
    cruise_error_thresh: float = 0.10
    cruise_lookahead_thresh: float = 0.10
    hard_brake_error_thresh: float = 0.90
    hard_brake_speed: float = 0.20
    error_deadband: float = 0.015


class LanePdFollower:
    def __init__(
        self,
        detect_cfg: LaneDetectConfig | None = None,
        pd_cfg: PdConfig | None = None,
    ) -> None:
        self.detect_cfg = detect_cfg or LaneDetectConfig()
        self.pd_cfg = pd_cfg or PdConfig()
        self.prev_error = 0.0
        self.prev_v: float | None = None
        self.last_center_x: float | None = None
        self.last_lane_width_px: float | None = None

    def _build_center_samples(
        self,
        rows: np.ndarray,
        left_samples: list[tuple[int, int]],
        right_samples: list[tuple[int, int]],
    ) -> list[tuple[float, int]]:
        left_by_y = {y: x for x, y in left_samples}
        right_by_y = {y: x for x, y in right_samples}
        centers: list[tuple[float, int]] = []
        for y in rows:
            yy = int(y)
            lx = left_by_y.get(yy)
            rx = right_by_y.get(yy)
            if (lx is not None) and (rx is not None):
                centers.append((0.5 * (lx + rx), yy))
            elif (lx is not None) and (self.last_lane_width_px is not None):
                centers.append((lx + 0.5 * self.last_lane_width_px, yy))
            elif (rx is not None) and (self.last_lane_width_px is not None):
                centers.append((rx - 0.5 * self.last_lane_width_px, yy))
        return centers

    def _masks(self, ipm_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(ipm_rgb, cv2.COLOR_RGB2HSV)
        yl = np.array(self.detect_cfg.yellow_lower_hsv, dtype=np.uint8)
        yu = np.array(self.detect_cfg.yellow_upper_hsv, dtype=np.uint8)
        bl = np.array(self.detect_cfg.blue_lower_hsv, dtype=np.uint8)
        bu = np.array(self.detect_cfg.blue_upper_hsv, dtype=np.uint8)
        yellow = cv2.inRange(hsv, yl, yu)
        blue = cv2.inRange(hsv, bl, bu)

        kernel = np.ones((3, 3), dtype=np.uint8)
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, kernel)
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, kernel)
        blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, kernel)
        blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, kernel)
        return yellow, blue

    def _estimate_lines(
        self,
        yellow: np.ndarray,
        blue: np.ndarray,
    ) -> tuple[float | None, float | None, np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
        h, w = yellow.shape[:2]
        y0 = int(max(0, min(h - 1, self.detect_cfg.roi_top_ratio * h)))
        y1 = int(max(0, min(h - 1, self.detect_cfg.roi_bottom_ratio * h)))
        if y1 <= y0:
            y1 = h - 1
            y0 = int(0.45 * h)

        rows = np.linspace(y1, y0, self.detect_cfg.sample_rows).astype(np.int32)

        left_samples: list[tuple[int, int]] = []
        right_samples: list[tuple[int, int]] = []
        for y in rows:
            left_xs = np.where(yellow[y] > 0)[0]
            right_xs = np.where(blue[y] > 0)[0]
            if left_xs.size >= self.detect_cfg.min_row_pixels:
                left_samples.append((int(np.median(left_xs)), int(y)))
            if right_xs.size >= self.detect_cfg.min_row_pixels:
                right_samples.append((int(np.median(right_xs)), int(y)))

        left_x = float(np.median([x for x, _ in left_samples])) if left_samples else None
        right_x = float(np.median([x for x, _ in right_samples])) if right_samples else None

        if left_x is not None and right_x is not None and (right_x - left_x) >= self.detect_cfg.min_lane_width_px:
            if self.last_lane_width_px is None:
                self.last_lane_width_px = right_x - left_x
            else:
                self.last_lane_width_px = 0.8 * self.last_lane_width_px + 0.2 * (right_x - left_x)
        return left_x, right_x, rows, left_samples, right_samples

    def update(self, ipm_rgb: np.ndarray, dt: float) -> tuple[VehicleCommand, dict[str, Any]]:
        h, w = ipm_rgb.shape[:2]
        yellow, blue = self._masks(ipm_rgb)
        left_x, right_x, rows, left_samples, right_samples = self._estimate_lines(yellow, blue)
        center_samples = self._build_center_samples(rows, left_samples, right_samples)

        valid = True
        if left_x is not None and right_x is not None:
            center_x = 0.5 * (left_x + right_x)
        elif left_x is not None and self.last_lane_width_px is not None:
            center_x = left_x + 0.5 * self.last_lane_width_px
        elif right_x is not None and self.last_lane_width_px is not None:
            center_x = right_x - 0.5 * self.last_lane_width_px
        elif self.last_center_x is not None:
            center_x = self.last_center_x
            valid = False
        else:
            center_x = 0.5 * w
            valid = False

        if self.last_center_x is None:
            smooth_center = center_x
        else:
            smooth_center = 0.7 * self.last_center_x + 0.3 * center_x
        self.last_center_x = smooth_center

        error = (smooth_center - 0.5 * w) / max(1.0, 0.5 * w)
        if abs(error) < self.pd_cfg.error_deadband:
            error = 0.0
        derivative = (error - self.prev_error) / max(dt, 1e-3)
        self.prev_error = error
        lookahead_error = 0.0
        if len(center_samples) >= 2:
            near_x = center_samples[0][0]
            far_x = center_samples[-1][0]
            lookahead_error = (far_x - near_x) / max(1.0, 0.5 * w)
        omega = -(self.pd_cfg.kp * error + self.pd_cfg.kd * derivative + self.pd_cfg.lookahead_steer_gain * lookahead_error)
        omega = float(np.clip(omega, -self.pd_cfg.max_wz, self.pd_cfg.max_wz))

        error_scale = 1.0 - self.pd_cfg.speed_error_gain * abs(error)
        turn_ratio = min(1.0, abs(omega) / max(1e-3, self.pd_cfg.turn_slowdown_wz_ref))
        turn_scale = 1.0 - self.pd_cfg.turn_slowdown_gain * turn_ratio
        lookahead_ratio = min(1.0, abs(lookahead_error) / max(1e-3, self.pd_cfg.lookahead_ref))
        lookahead_scale = 1.0 - self.pd_cfg.lookahead_slowdown_gain * lookahead_ratio
        desired_v = self.pd_cfg.max_speed * max(0.0, error_scale) * max(0.0, turn_scale) * max(0.0, lookahead_scale)
        if abs(error) < self.pd_cfg.cruise_error_thresh and abs(lookahead_error) < self.pd_cfg.cruise_lookahead_thresh:
            desired_v = max(desired_v, self.pd_cfg.cruise_speed_ratio * self.pd_cfg.max_speed)
        v = float(np.clip(desired_v, self.pd_cfg.min_speed, self.pd_cfg.max_speed))
        if not valid:
            v = min(v, self.pd_cfg.lost_speed)
        hard_brake = abs(error) > self.pd_cfg.hard_brake_error_thresh
        if hard_brake:
            v = min(v, self.pd_cfg.hard_brake_speed)
        alpha = float(np.clip(self.pd_cfg.speed_smooth_alpha, 0.0, 1.0))
        if self.prev_v is None:
            self.prev_v = v
        else:
            dv_up = max(0.0, self.pd_cfg.max_accel) * max(dt, 1e-3)
            dv_down = max(0.0, self.pd_cfg.max_decel) * max(dt, 1e-3)
            if hard_brake:
                v_limited = v
            else:
                v_limited = float(np.clip(v, self.prev_v - dv_down, self.prev_v + dv_up))
            self.prev_v = (1.0 - alpha) * self.prev_v + alpha * v_limited
        v = max(0.0, float(self.prev_v))

        cmd = VehicleCommand(linear_x=float(v), angular_z=float(omega))
        debug = {
            "yellow_mask": yellow,
            "blue_mask": blue,
            "left_x": left_x,
            "right_x": right_x,
            "center_x": float(smooth_center),
            "error": float(error),
            "valid": bool(valid),
            "rows": rows,
            "left_samples": left_samples,
            "right_samples": right_samples,
            "center_samples": center_samples,
            "cmd_v": cmd.linear_x,
            "cmd_w": cmd.angular_z,
            "desired_v": desired_v,
            "turn_ratio": turn_ratio,
            "lookahead_error": float(lookahead_error),
            "lookahead_ratio": float(lookahead_ratio),
        }
        return cmd, debug
