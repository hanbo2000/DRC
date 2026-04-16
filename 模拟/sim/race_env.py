from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import pybullet as p
import pybullet_data

from .diff_drive_car import DiffDriveCar, VehicleCommand
from .track_map import TrackMap


@dataclass
class SimConfig:
    gui: bool = True
    timestep: float = 1.0 / 240.0
    map_path: Path = Path("resource/ground/map.png")
    pixels_per_meter: float | None = None
    target_long_edge_m: float = 12.0
    debug_camera_mode: str = "manual"
    debug_camera_target: str = "car"
    follow_car_camera_center: bool = True
    use_fixed_timestep: bool = True


class RaceSimEnv:
    def __init__(self, config: SimConfig | None = None) -> None:
        self.config = config or SimConfig()
        self.client_id = self._connect(gui=self.config.gui)
        self.map = TrackMap(
            self.config.map_path,
            pixels_per_meter=self.config.pixels_per_meter,
            target_long_edge_m=self.config.target_long_edge_m,
        )
        self.track_id: int | None = None
        self.car: DiffDriveCar | None = None
        self.reset()

    def _connect(self, gui: bool) -> int:
        mode = p.GUI if gui else p.DIRECT
        client_id = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0, physicsClientId=client_id)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0, physicsClientId=client_id)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0, physicsClientId=client_id)
            if hasattr(p, "COV_ENABLE_MOUSE_PICKING"):
                # Disable object dragging so mouse drag controls camera orbit/pan.
                p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 0, physicsClientId=client_id)
            if hasattr(p, "COV_ENABLE_GUI"):
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1, physicsClientId=client_id)
        return client_id

    def _fit_debug_camera(self) -> None:
        if not self.config.gui:
            return
        target = [0.0, 0.0, 0.0]
        if self.config.debug_camera_target == "car" and self.car is not None:
            x, y, _ = self.car.get_pose2d()
            target = [float(x), float(y), 0.05]

        distance = 0.75 * max(self.map.width_m, self.map.height_m) + 2.0
        if self.config.debug_camera_mode == "manual":
            yaw = 35.0
            pitch = -28.0
        elif self.config.debug_camera_mode == "topdown":
            yaw = 0.0
            pitch = -89.0
        else:
            yaw = 38.0
            pitch = -32.0
        p.resetDebugVisualizerCamera(
            cameraDistance=distance,
            cameraYaw=yaw,
            cameraPitch=pitch,
            cameraTargetPosition=target,
            physicsClientId=self.client_id,
        )

    def _update_debug_camera_target(self) -> None:
        if not self.config.gui or self.car is None:
            return
        if self.config.debug_camera_target != "car" or (not self.config.follow_car_camera_center):
            return
        cam = p.getDebugVisualizerCamera(physicsClientId=self.client_id)
        # Some PyBullet builds return 11 fields (without target position).
        # Use yaw/pitch/distance whenever they are available to avoid resetting user zoom.
        if len(cam) >= 11:
            yaw = float(cam[8])
            pitch = float(cam[9])
            distance = float(cam[10])
        else:
            distance = 0.75 * max(self.map.width_m, self.map.height_m) + 2.0
            if self.config.debug_camera_mode == "topdown":
                yaw, pitch = 0.0, -89.0
            else:
                yaw, pitch = 35.0, -28.0
        x, y, _ = self.car.get_pose2d()
        p.resetDebugVisualizerCamera(
            cameraDistance=distance,
            cameraYaw=yaw,
            cameraPitch=pitch,
            cameraTargetPosition=[float(x), float(y), 0.05],
            physicsClientId=self.client_id,
        )

    def reset(self) -> Dict[str, float]:
        p.resetSimulation(physicsClientId=self.client_id)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(self.config.timestep, physicsClientId=self.client_id)

        self.track_id = self.map.load_into_sim(self.client_id)
        spawn_x, spawn_y, spawn_yaw = self.map.detect_start_pose(car_z=0.08)
        # Use map-detected heading directly (no extra rotation compensation).
        spawn_base_yaw = spawn_yaw
        self.car = DiffDriveCar(
            client_id=self.client_id,
            spawn_xyz=(spawn_x, spawn_y, 0.08),
            spawn_yaw=float(spawn_base_yaw),
        )
        self.car.update_camera_marker_pose()
        self._fit_debug_camera()
        return self.get_vehicle_state()

    def close(self) -> None:
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)

    def set_cmd_vel(self, linear_x: float, angular_z: float) -> None:
        if self.car is None:
            return
        self.car.set_cmd_vel(VehicleCommand(linear_x=linear_x, angular_z=angular_z))

    def step(self, n_substeps: int = 1, sleep_if_gui: bool = True) -> Dict[str, float]:
        for _ in range(max(1, n_substeps)):
            p.stepSimulation(physicsClientId=self.client_id)
            if self.car is not None:
                self.car.update_camera_marker_pose()
            if self.config.gui and self.config.use_fixed_timestep and sleep_if_gui:
                time.sleep(self.config.timestep)
        self._update_debug_camera_target()
        return self.get_vehicle_state()

    def get_vehicle_state(self) -> Dict[str, float]:
        if self.car is None:
            return {}
        x, y, yaw = self.car.get_pose2d()
        vx, wz = self.car.get_twist()
        return {
            "x": x,
            "y": y,
            "yaw": yaw,
            "vx": vx,
            "wz": wz,
        }

    def get_first_person_image(
        self,
        width: int = 640,
        height: int = 360,
        renderer: int = p.ER_TINY_RENDERER,
    ) -> Dict[str, np.ndarray]:
        if self.car is None:
            raise RuntimeError("Car is not initialized.")
        return self.car.capture_first_person(width=width, height=height, renderer=renderer)

    def get_third_person_image(
        self,
        distance: float = 1.2,
        yaw_offset_deg: float = 0.0,
        pitch_deg: float = -28.0,
        width: int = 960,
        height: int = 540,
        renderer: int = p.ER_TINY_RENDERER,
    ) -> Dict[str, np.ndarray]:
        if self.car is None:
            raise RuntimeError("Car is not initialized.")
        x, y, yaw = self.car.get_pose2d()
        cam_yaw = np.degrees(yaw) + yaw_offset_deg
        cam_target = [x, y, 0.05]
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=cam_target,
            distance=distance,
            yaw=cam_yaw,
            pitch=pitch_deg,
            roll=0.0,
            upAxisIndex=2,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=75.0,
            aspect=float(width) / float(height),
            nearVal=0.02,
            farVal=30.0,
        )
        _, _, rgb, depth, seg = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=renderer,
            physicsClientId=self.client_id,
        )
        rgb_arr = np.reshape(np.array(rgb, dtype=np.uint8), (height, width, 4))[:, :, :3]
        depth_arr = np.reshape(np.array(depth, dtype=np.float32), (height, width))
        seg_arr = np.reshape(np.array(seg, dtype=np.int32), (height, width))
        return {"rgb": rgb_arr, "depth": depth_arr, "seg": seg_arr}
