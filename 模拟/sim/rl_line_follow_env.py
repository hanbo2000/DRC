from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

from .lane_pd_follower import LanePdFollower, PdConfig
from .race_env import RaceSimEnv, SimConfig
from .rl_track_prior import JsonTrackPrior, TrackProjection


@dataclass
class RlEnvConfig:
    gui: bool = False
    map_png: Path = Path("map.png")
    map_json: Path = Path("map.json")
    pixels_per_meter: float | None = None
    target_long_edge_m: float = 12.0
    timestep: float = 1.0 / 240.0
    control_substeps: int = 4
    max_steps: int = 1000
    view_width: int = 200
    view_height: int = 120
    ipm_width: int = 200
    ipm_height: int = 120
    ipm_top_pct: int = 43
    ipm_bottom_pct: int = 97
    ipm_height_pct: int = 40
    off_track_ratio_limit: float = 1.30
    off_track_hard_ratio_limit: float = 1.85
    off_track_patience_steps: int = 6
    off_track_warning_penalty: float = 0.07
    time_penalty: float = 0.01
    progress_reward_gain: float = 3.0
    forward_speed_gain: float = 0.10
    center_penalty_gain: float = 0.08
    heading_penalty_gain: float = 0.05
    vision_penalty_gain: float = 0.04
    backward_penalty: float = 0.30
    stall_penalty: float = 0.03
    off_track_penalty: float = 6.0
    finish_bonus: float = 20.0
    random_spawn: bool = True
    spawn_pos_std_m: float = 0.10
    spawn_yaw_std_rad: float = 0.20
    renderer: str = "tiny"


def _compute_ipm_from_trapezoid(
    rgb: np.ndarray,
    out_w: int,
    out_h: int,
    top_pct: int,
    bottom_pct: int,
    height_pct: int,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    cx = 0.5 * w
    bottom_y = float(h - 1)
    trap_h = max(4.0, (height_pct / 100.0) * h)
    top_y = max(0.0, bottom_y - trap_h)
    top_half = 0.5 * (top_pct / 100.0) * w
    bottom_half = 0.5 * (bottom_pct / 100.0) * w
    src = np.array(
        [
            [max(0.0, cx - top_half), top_y],
            [min(float(w - 1), cx + top_half), top_y],
            [min(float(w - 1), cx + bottom_half), bottom_y],
            [max(0.0, cx - bottom_half), bottom_y],
        ],
        dtype=np.float32,
    )
    dst = np.array(
        [[0.0, 0.0], [float(out_w - 1), 0.0], [float(out_w - 1), float(out_h - 1)], [0.0, float(out_h - 1)]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        rgb,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


class RlLineFollowEnv:
    def __init__(self, cfg: RlEnvConfig | None = None) -> None:
        self.cfg = cfg or RlEnvConfig()
        self.renderer = p.ER_TINY_RENDERER if self.cfg.renderer == "tiny" else p.ER_BULLET_HARDWARE_OPENGL
        self.env = RaceSimEnv(
            SimConfig(
                gui=self.cfg.gui,
                timestep=self.cfg.timestep,
                map_path=self.cfg.map_png,
                pixels_per_meter=self.cfg.pixels_per_meter,
                target_long_edge_m=self.cfg.target_long_edge_m,
                use_fixed_timestep=False,
            )
        )
        self.prior = JsonTrackPrior(self.cfg.map_json, self.env.map)
        self.half_width_m = self.prior.estimate_half_width_m()
        self._pd_cfg = PdConfig(
            max_speed=0.8,
            min_speed=0.2,
            max_wz=2.8,
            kp=1.6,
            kd=0.25,
        )
        self.obs_follower = LanePdFollower(pd_cfg=self._pd_cfg)
        self.teacher_follower = LanePdFollower(pd_cfg=self._pd_cfg)
        # [linear_x, angular_z]
        self.action_set = np.array(
            [
                [0.25, 0.0],
                [0.40, 0.0],
                [0.55, 0.0],
                [0.55, 0.8],
                [0.55, -0.8],
                [0.45, 1.6],
                [0.45, -1.6],
                [0.35, 2.4],
                [0.35, -2.4],
            ],
            dtype=np.float32,
        )
        self.rng = np.random.default_rng(0)
        self.step_count = 0
        self.prev_proj: TrackProjection | None = None
        self.last_obs = np.zeros(7, dtype=np.float32)
        self.episode_forward_m = 0.0
        self.off_track_streak = 0

    def close(self) -> None:
        self.env.close()

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))

    def _randomize_spawn_pose(self) -> None:
        if (not self.cfg.random_spawn) or self.env.car is None:
            return
        body = self.env.car.body_id
        if body is None:
            return

        sx, sy = float(self.prior.start_world[0]), float(self.prior.start_world[1])
        sproj = self.prior.project(sx, sy, 0.0)
        yaw_ref = float(sproj.heading_ref)
        tx, ty = math.cos(yaw_ref), math.sin(yaw_ref)
        nx, ny = -math.sin(yaw_ref), math.cos(yaw_ref)

        along = float(self.rng.normal(0.0, 0.45 * self.cfg.spawn_pos_std_m))
        lateral = float(self.rng.normal(0.0, self.cfg.spawn_pos_std_m))
        lateral = float(np.clip(lateral, -0.7 * self.half_width_m, 0.7 * self.half_width_m))
        yaw = yaw_ref + float(self.rng.normal(0.0, self.cfg.spawn_yaw_std_rad))
        pos = [sx + along * tx + lateral * nx, sy + along * ty + lateral * ny, 0.08]
        quat = p.getQuaternionFromEuler([0.0, 0.0, yaw])
        p.resetBasePositionAndOrientation(body, pos, quat, physicsClientId=self.env.client_id)
        p.resetBaseVelocity(body, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=self.env.client_id)
        self.env.car.update_camera_marker_pose()

    def _reset_followers(self) -> None:
        self.obs_follower = LanePdFollower(pd_cfg=self._pd_cfg)
        self.teacher_follower = LanePdFollower(pd_cfg=self._pd_cfg)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.seed(seed)
        state = self.env.reset()
        self._randomize_spawn_pose()
        self._reset_followers()
        if self.env.car is not None:
            self.env.car.set_cmd_vel(self._cmd(0.0, 0.0))
        self.step_count = 0
        self.episode_forward_m = 0.0
        self.off_track_streak = 0
        self.prev_proj = self.prior.project(state["x"], state["y"], state["yaw"])
        obs = self._build_observation(state)
        self.last_obs = obs
        info = {"track_length_m": self.prior.track_length_m, "half_width_m": self.half_width_m}
        return obs, info

    def _cmd(self, linear: float, angular: float):
        from .diff_drive_car import VehicleCommand

        return VehicleCommand(linear_x=float(linear), angular_z=float(angular))

    def _capture_ipm(self) -> np.ndarray:
        frame = self.env.get_first_person_image(
            width=self.cfg.view_width,
            height=self.cfg.view_height,
            renderer=self.renderer,
        )
        return _compute_ipm_from_trapezoid(
            frame["rgb"],
            out_w=self.cfg.ipm_width,
            out_h=self.cfg.ipm_height,
            top_pct=self.cfg.ipm_top_pct,
            bottom_pct=self.cfg.ipm_bottom_pct,
            height_pct=self.cfg.ipm_height_pct,
        )

    def _visual_features(self) -> tuple[float, float, float]:
        ipm = self._capture_ipm()
        dt = self.env.config.timestep * self.cfg.control_substeps
        _, dbg = self.obs_follower.update(ipm, dt=max(1e-3, dt))
        return float(dbg["error"]), float(dbg["lookahead_error"]), 1.0 if dbg["valid"] else 0.0

    def _nearest_action_index(self, linear_x: float, angular_z: float) -> int:
        dv = (self.action_set[:, 0] - float(linear_x)) / 0.35
        dw = (self.action_set[:, 1] - float(angular_z)) / 1.4
        d2 = dv * dv + dw * dw
        return int(np.argmin(d2))

    def teacher_action_from_pid(self) -> int:
        ipm = self._capture_ipm()
        dt = self.env.config.timestep * self.cfg.control_substeps
        cmd, _ = self.teacher_follower.update(ipm, dt=max(1e-3, dt))
        return self._nearest_action_index(cmd.linear_x, cmd.angular_z)

    def _build_observation(self, state: dict) -> np.ndarray:
        proj = self.prior.project(state["x"], state["y"], state["yaw"])
        vision_error, lookahead_error, vision_valid = self._visual_features()
        norm_cte = float(np.clip(proj.cte_m / max(1e-6, self.half_width_m), -2.0, 2.0))
        norm_heading = float(np.clip(proj.heading_error / math.pi, -1.0, 1.0))
        speed = float(np.clip(state["vx"], -1.5, 2.0))
        episode_progress = float(np.clip(self.episode_forward_m / max(1e-6, self.prior.track_length_m), 0.0, 1.0))
        obs = np.array(
            [
                vision_error,
                lookahead_error,
                vision_valid,
                norm_cte,
                norm_heading,
                episode_progress,
                speed,
            ],
            dtype=np.float32,
        )
        return obs

    def step(self, action_index: int) -> tuple[np.ndarray, float, bool, dict]:
        idx = int(np.clip(action_index, 0, self.action_set.shape[0] - 1))
        cmd = self.action_set[idx]
        self.env.set_cmd_vel(float(cmd[0]), float(cmd[1]))
        state = self.env.step(
            n_substeps=max(1, self.cfg.control_substeps),
            sleep_if_gui=self.cfg.gui,
        )
        self.step_count += 1

        if self.prev_proj is None:
            self.prev_proj = self.prior.project(state["x"], state["y"], state["yaw"])
        proj = self.prior.project(state["x"], state["y"], state["yaw"])
        obs = self._build_observation(state)

        ds = self.prior.delta_s(self.prev_proj.s, proj.s)
        ds_reward = float(np.clip(ds, -0.05, 0.08))
        self.episode_forward_m += max(0.0, ds_reward)
        dt = self.env.config.timestep * self.cfg.control_substeps
        norm_cte = abs(float(obs[3]))
        norm_heading = abs(float(obs[4]))
        vision_error = abs(float(obs[0]))
        reward = 0.0
        reward += self.cfg.progress_reward_gain * ds_reward
        reward += self.cfg.forward_speed_gain * max(0.0, float(state["vx"])) * dt
        reward -= self.cfg.time_penalty
        reward -= self.cfg.center_penalty_gain * norm_cte
        reward -= self.cfg.heading_penalty_gain * norm_heading
        reward -= self.cfg.vision_penalty_gain * vision_error

        if ds < -0.02:
            reward -= self.cfg.backward_penalty
        if abs(float(state["vx"])) < 0.05 and float(cmd[0]) > 0.35:
            reward -= self.cfg.stall_penalty

        done = False
        reason = "running"
        inside_bounds = self.prior.is_inside_map_bounds(state["x"], state["y"])
        cte_abs = abs(proj.cte_m)
        on_track_soft = cte_abs <= (self.cfg.off_track_ratio_limit * self.half_width_m)
        on_track_hard = cte_abs <= (self.cfg.off_track_hard_ratio_limit * self.half_width_m)
        if not on_track_soft:
            self.off_track_streak += 1
            reward -= self.cfg.off_track_warning_penalty * float(self.off_track_streak)
        else:
            self.off_track_streak = 0

        if (not inside_bounds) or (not on_track_hard) or (self.off_track_streak >= self.cfg.off_track_patience_steps):
            done = True
            reason = "off_track"
            reward -= self.cfg.off_track_penalty
        elif self.prior.reached_finish(
            state["x"],
            state["y"],
            proj.progress,
            traveled_m=self.episode_forward_m,
        ):
            done = True
            reason = "finish"
            reward += self.cfg.finish_bonus
        elif self.step_count >= self.cfg.max_steps:
            done = True
            reason = "timeout"

        self.prev_proj = proj
        self.last_obs = obs
        info = {
            "reason": reason,
            "progress": float(proj.progress),
            "episode_progress": float(np.clip(self.episode_forward_m / max(1e-6, self.prior.track_length_m), 0.0, 2.0)),
            "episode_forward_m": float(self.episode_forward_m),
            "episode_len": int(self.step_count),
            "s_m": float(proj.s),
            "cte_m": float(proj.cte_m),
            "heading_error": float(proj.heading_error),
            "ds": float(ds),
            "on_track": bool(on_track_soft),
            "off_track_streak": int(self.off_track_streak),
        }
        return obs, float(reward), done, info
