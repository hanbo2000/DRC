from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pybullet as p


@dataclass
class VehicleCommand:
    linear_x: float
    angular_z: float


@dataclass
class CameraConfig:
    fov_deg: float = 110.0
    pitch_deg: float = 30.0
    near: float = 0.02
    far: float = 20.0
    image_width: int = 640
    image_height: int = 360
    mount_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.4)
    marker_back_offset: float = 0.02
    marker_radius: float = 0.012


@dataclass
class VehicleParams:
    base_length: float = 0.22
    base_width: float = 0.18
    base_height: float = 0.06
    base_mass: float = 2.2
    wheel_radius: float = 0.04
    wheel_width: float = 0.02
    wheel_mass: float = 0.2
    wheel_track: float = 0.175
    drive_wheel_x: float = 0.065
    caster_radius: float = 0.02
    caster_mass: float = 0.05
    caster_x: float = -0.10
    base_com_shift_x: float = 0.02
    base_com_shift_z: float = -0.015
    motor_max_force: float = 3.5
    max_linear_speed: float = 8.0
    max_angular_speed: float = 7.0


def _rotate_vec(quat_xyzw: tuple[float, float, float, float], vec: np.ndarray) -> np.ndarray:
    mat = np.array(p.getMatrixFromQuaternion(quat_xyzw), dtype=np.float64).reshape(3, 3)
    return mat @ vec


class DiffDriveCar:
    def __init__(
        self,
        client_id: int,
        spawn_xyz: tuple[float, float, float],
        spawn_yaw: float,
        params: VehicleParams | None = None,
        camera: CameraConfig | None = None,
    ) -> None:
        self.client_id = client_id
        self.params = params or VehicleParams()
        self.camera = camera or CameraConfig()
        self.heading_yaw_offset = 0.0
        self.camera_marker_id: int | None = None
        self.camera_marker_local = np.array(
            [
                self.camera.mount_offset_xyz[0] - self.camera.marker_back_offset,
                self.camera.mount_offset_xyz[1],
                self.camera.mount_offset_xyz[2],
            ],
            dtype=np.float64,
        )
        self.body_id = self._build(spawn_xyz, spawn_yaw)
        self.update_camera_marker_pose()

    def _build(self, spawn_xyz: tuple[float, float, float], spawn_yaw: float) -> int:
        prm = self.params
        wheel_quat = p.getQuaternionFromEuler([math.pi * 0.5, 0.0, 0.0])
        base_col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[0.5 * prm.base_length, 0.5 * prm.base_width, 0.5 * prm.base_height],
            physicsClientId=self.client_id,
        )
        base_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.5 * prm.base_length, 0.5 * prm.base_width, 0.5 * prm.base_height],
            rgbaColor=[0.18, 0.18, 0.22, 1.0],
            physicsClientId=self.client_id,
        )

        wheel_col = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=prm.wheel_radius,
            height=prm.wheel_width,
            collisionFrameOrientation=wheel_quat,
            physicsClientId=self.client_id,
        )
        wheel_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=prm.wheel_radius,
            length=prm.wheel_width,
            visualFrameOrientation=wheel_quat,
            rgbaColor=[0.05, 0.05, 0.05, 1.0],
            physicsClientId=self.client_id,
        )

        caster_col = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=prm.caster_radius,
            physicsClientId=self.client_id,
        )
        caster_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=prm.caster_radius,
            rgbaColor=[0.35, 0.35, 0.35, 1.0],
            physicsClientId=self.client_id,
        )

        base_center_z = spawn_xyz[2]
        wheel_center_z = prm.wheel_radius
        wheel_rel_z = wheel_center_z - base_center_z
        caster_rel_z = prm.caster_radius - base_center_z

        body_id = p.createMultiBody(
            baseMass=prm.base_mass,
            baseCollisionShapeIndex=base_col,
            baseVisualShapeIndex=base_vis,
            basePosition=spawn_xyz,
            baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, spawn_yaw]),
            baseInertialFramePosition=[prm.base_com_shift_x, 0.0, prm.base_com_shift_z],
            linkMasses=[prm.wheel_mass, prm.wheel_mass, prm.caster_mass],
            linkCollisionShapeIndices=[wheel_col, wheel_col, caster_col],
            linkVisualShapeIndices=[wheel_vis, wheel_vis, caster_vis],
            linkPositions=[
                [prm.drive_wheel_x, 0.5 * prm.wheel_track, wheel_rel_z],
                [prm.drive_wheel_x, -0.5 * prm.wheel_track, wheel_rel_z],
                [prm.caster_x, 0.0, caster_rel_z],
            ],
            linkOrientations=[
                p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
                p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
                p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
            ],
            linkInertialFramePositions=[[0.0, 0.0, 0.0]] * 3,
            linkInertialFrameOrientations=[p.getQuaternionFromEuler([0.0, 0.0, 0.0])] * 3,
            linkParentIndices=[0, 0, 0],
            linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_REVOLUTE, p.JOINT_FIXED],
            linkJointAxis=[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            physicsClientId=self.client_id,
        )

        self.left_wheel_joint = 0
        self.right_wheel_joint = 1
        self.caster_link = 2

        p.changeDynamics(body_id, -1, lateralFriction=0.8, physicsClientId=self.client_id)
        p.changeDynamics(
            body_id,
            self.left_wheel_joint,
            lateralFriction=1.7,
            spinningFriction=0.02,
            rollingFriction=0.01,
            physicsClientId=self.client_id,
        )
        p.changeDynamics(
            body_id,
            self.right_wheel_joint,
            lateralFriction=1.7,
            spinningFriction=0.02,
            rollingFriction=0.01,
            physicsClientId=self.client_id,
        )
        p.changeDynamics(
            body_id,
            self.caster_link,
            lateralFriction=0.03,
            spinningFriction=0.0,
            rollingFriction=0.0,
            physicsClientId=self.client_id,
        )
        p.setJointMotorControl2(
            body_id,
            self.left_wheel_joint,
            p.VELOCITY_CONTROL,
            targetVelocity=0.0,
            force=0.0,
            physicsClientId=self.client_id,
        )
        p.setJointMotorControl2(
            body_id,
            self.right_wheel_joint,
            p.VELOCITY_CONTROL,
            targetVelocity=0.0,
            force=0.0,
            physicsClientId=self.client_id,
        )

        marker_col = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=self.camera.marker_radius,
            physicsClientId=self.client_id,
        )
        marker_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.camera.marker_radius,
            rgbaColor=[0.55, 0.55, 0.55, 1.0],
            physicsClientId=self.client_id,
        )
        self.camera_marker_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=marker_col,
            baseVisualShapeIndex=marker_vis,
            basePosition=list(spawn_xyz),
            physicsClientId=self.client_id,
        )
        return body_id

    def update_camera_marker_pose(self) -> None:
        if self.camera_marker_id is None:
            return
        pos, quat = p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client_id)
        marker_world = np.array(pos, dtype=np.float64) + _rotate_vec(quat, self.camera_marker_local)
        p.resetBasePositionAndOrientation(
            self.camera_marker_id,
            marker_world.tolist(),
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client_id,
        )

    def set_cmd_vel(self, cmd: VehicleCommand) -> None:
        prm = self.params
        v = float(np.clip(cmd.linear_x, -prm.max_linear_speed, prm.max_linear_speed))
        w = float(np.clip(cmd.angular_z, -prm.max_angular_speed, prm.max_angular_speed))
        # Standard differential-drive mapping:
        # +linear_x -> forward, +angular_z -> CCW (left turn, top view).
        left_speed = (v - 0.5 * w * prm.wheel_track) / prm.wheel_radius
        right_speed = (v + 0.5 * w * prm.wheel_track) / prm.wheel_radius

        p.setJointMotorControl2(
            self.body_id,
            self.left_wheel_joint,
            p.VELOCITY_CONTROL,
            targetVelocity=left_speed,
            force=prm.motor_max_force,
            physicsClientId=self.client_id,
        )
        p.setJointMotorControl2(
            self.body_id,
            self.right_wheel_joint,
            p.VELOCITY_CONTROL,
            targetVelocity=right_speed,
            force=prm.motor_max_force,
            physicsClientId=self.client_id,
        )

    def get_pose2d(self) -> tuple[float, float, float]:
        pos, quat = p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client_id)
        base_yaw = p.getEulerFromQuaternion(quat)[2]
        yaw = math.atan2(math.sin(base_yaw + self.heading_yaw_offset), math.cos(base_yaw + self.heading_yaw_offset))
        return float(pos[0]), float(pos[1]), float(yaw)

    def get_twist(self) -> tuple[float, float]:
        lin, ang = p.getBaseVelocity(self.body_id, physicsClientId=self.client_id)
        _, _, yaw = self.get_pose2d()
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
        lin_vec = np.array(lin, dtype=np.float64)
        forward_speed = float(np.dot(lin_vec, heading))
        return forward_speed, float(ang[2])

    def _camera_matrices(
        self,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[list[float], list[float], int, int]:
        width = width or self.camera.image_width
        height = height or self.camera.image_height

        pos, quat = p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client_id)
        eye_offset = np.array(self.camera.mount_offset_xyz, dtype=np.float64)
        pitch = math.radians(self.camera.pitch_deg)
        local_forward = np.array([math.cos(pitch), 0.0, -math.sin(pitch)], dtype=np.float64)
        local_up = np.array([math.sin(pitch), 0.0, math.cos(pitch)], dtype=np.float64)

        eye = np.array(pos, dtype=np.float64) + _rotate_vec(quat, eye_offset)
        forward = _rotate_vec(quat, local_forward)
        up = _rotate_vec(quat, local_up)
        target = eye + 8.0 * forward

        view = p.computeViewMatrix(eye.tolist(), target.tolist(), up.tolist())
        proj = p.computeProjectionMatrixFOV(
            fov=self.camera.fov_deg,
            aspect=float(width) / float(height),
            nearVal=self.camera.near,
            farVal=self.camera.far,
        )
        return view, proj, width, height

    def capture_first_person(
        self,
        width: int | None = None,
        height: int | None = None,
        renderer: int = p.ER_TINY_RENDERER,
    ) -> Dict[str, np.ndarray]:
        view, proj, width, height = self._camera_matrices(width=width, height=height)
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
