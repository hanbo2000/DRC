from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import cv2
import numpy as np


@dataclass
class IpmCameraInfo:
    focalLengthX: float
    focalLengthY: float
    opticalCenterX: float
    opticalCenterY: float
    cameraHeight: float
    pitch: float
    yaw: float = 0.0
    roll: float = 0.0


def _get_vanishing_point(camera: IpmCameraInfo) -> np.ndarray:
    vpp = np.array(
        [
            [sin(camera.yaw * pi / 180.0) / cos(camera.pitch * pi / 180.0)],
            [cos(camera.yaw * pi / 180.0) / cos(camera.pitch * pi / 180.0)],
            [0.0],
        ],
        dtype=np.float32,
    )
    tyaw = np.array(
        [
            [cos(camera.yaw * pi / 180.0), -sin(camera.yaw * pi / 180.0), 0.0],
            [sin(camera.yaw * pi / 180.0), cos(camera.yaw * pi / 180.0), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    tpitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -sin(camera.pitch * pi / 180.0), -cos(camera.pitch * pi / 180.0)],
            [0.0, cos(camera.pitch * pi / 180.0), -sin(camera.pitch * pi / 180.0)],
        ],
        dtype=np.float32,
    )
    t1 = np.array(
        [
            [camera.focalLengthX, 0.0, camera.opticalCenterX],
            [0.0, camera.focalLengthY, camera.opticalCenterY],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return (t1 @ tyaw @ tpitch @ vpp).reshape(3)


def _image_to_ground(uv: np.ndarray, camera: IpmCameraInfo) -> np.ndarray:
    c1 = cos(camera.pitch * pi / 180.0)
    s1 = sin(camera.pitch * pi / 180.0)
    c2 = cos(camera.yaw * pi / 180.0)
    s2 = sin(camera.yaw * pi / 180.0)

    mat = np.array(
        [
            [
                -camera.cameraHeight * c2 / camera.focalLengthX,
                camera.cameraHeight * s1 * s2 / camera.focalLengthY,
                (camera.cameraHeight * c2 * camera.opticalCenterX / camera.focalLengthX)
                - (camera.cameraHeight * s1 * s2 * camera.opticalCenterY / camera.focalLengthY)
                - camera.cameraHeight * c1 * s2,
            ],
            [
                camera.cameraHeight * s2 / camera.focalLengthX,
                camera.cameraHeight * s1 * c2 / camera.focalLengthY,
                (-camera.cameraHeight * s2 * camera.opticalCenterX / camera.focalLengthX)
                - (camera.cameraHeight * s1 * c2 * camera.opticalCenterY / camera.focalLengthY)
                - camera.cameraHeight * c1 * c2,
            ],
            [
                0.0,
                camera.cameraHeight * c1 / camera.focalLengthY,
                (-camera.cameraHeight * c1 * camera.opticalCenterY / camera.focalLengthY)
                + camera.cameraHeight * s1,
            ],
            [0.0, -c1 / camera.focalLengthY, (c1 * camera.opticalCenterY / camera.focalLengthY) - s1],
        ],
        dtype=np.float32,
    )
    in3 = np.vstack([uv, np.ones((1, uv.shape[1]), dtype=np.float32)])
    out4 = mat @ in3
    denom = out4[3:4, :]
    out4[:2, :] /= denom
    return out4[:2, :]


def _ground_to_image(xy: np.ndarray, camera: IpmCameraInfo) -> np.ndarray:
    c1 = cos(camera.pitch * pi / 180.0)
    s1 = sin(camera.pitch * pi / 180.0)
    c2 = cos(camera.yaw * pi / 180.0)
    s2 = sin(camera.yaw * pi / 180.0)

    in3 = np.vstack(
        [
            xy[:2, :],
            np.ones((1, xy.shape[1]), dtype=np.float32) * (-camera.cameraHeight),
        ]
    )
    mat = np.array(
        [
            [
                camera.focalLengthX * c2 + c1 * s2 * camera.opticalCenterX,
                -camera.focalLengthX * s2 + c1 * c2 * camera.opticalCenterX,
                -s1 * camera.opticalCenterX,
            ],
            [
                s2 * (-camera.focalLengthY * s1 + c1 * camera.opticalCenterY),
                c2 * (-camera.focalLengthY * s1 + c1 * camera.opticalCenterY),
                -camera.focalLengthY * c1 - s1 * camera.opticalCenterY,
            ],
            [c1 * s2, c1 * c2, -s1],
        ],
        dtype=np.float32,
    )
    out3 = mat @ in3
    out3[:2, :] /= out3[2:3, :]
    return out3[:2, :]


@dataclass
class IpmConfig:
    out_width: int
    out_height: int
    roi_left: int
    roi_right: int
    roi_top: int
    roi_bottom: int


class IpmTransformer:
    def __init__(self, camera_info: IpmCameraInfo, config: IpmConfig) -> None:
        self.camera_info = camera_info
        self.config = config
        self.map_x, self.map_y = self._build_remap()

    @staticmethod
    def from_fov(
        image_width: int,
        image_height: int,
        fov_deg: float,
        pitch_deg: float,
        camera_height_m: float,
        out_width: int | None = None,
        out_height: int | None = None,
        roi_top_ratio: float = 0.35,
    ) -> "IpmTransformer":
        fy = image_height / (2.0 * np.tan(np.deg2rad(fov_deg) * 0.5))
        fx = fy
        cx = image_width * 0.5
        cy = image_height * 0.5
        cam = IpmCameraInfo(
            focalLengthX=float(fx),
            focalLengthY=float(fy),
            opticalCenterX=float(cx),
            opticalCenterY=float(cy),
            cameraHeight=float(camera_height_m * 1000.0),
            pitch=float(pitch_deg),
            yaw=0.0,
            roll=0.0,
        )
        cfg = IpmConfig(
            out_width=int(out_width or image_width),
            out_height=int(out_height or image_height),
            roi_left=0,
            roi_right=image_width - 1,
            roi_top=int(image_height * roi_top_ratio),
            roi_bottom=image_height - 1,
        )
        return IpmTransformer(cam, cfg)

    def _build_remap(self) -> tuple[np.ndarray, np.ndarray]:
        vp = _get_vanishing_point(self.camera_info)
        vp_x = float(vp[0])
        vp_y = float(vp[1])
        top = float(max(self.config.roi_top, int(vp_y)))

        uv_limits = np.array(
            [
                [vp_x, float(self.config.roi_right), float(self.config.roi_left), vp_x],
                [top, top, top, float(self.config.roi_bottom)],
            ],
            dtype=np.float32,
        )
        xy_limits = _image_to_ground(uv_limits, self.camera_info)
        row1 = xy_limits[0, :]
        row2 = xy_limits[1, :]
        xf_min = float(np.min(row1))
        xf_max = float(np.max(row1))
        yf_min = float(np.min(row2))
        yf_max = float(np.max(row2))

        out_row = self.config.out_height
        out_col = self.config.out_width
        step_row = (yf_max - yf_min) / max(out_row, 1)
        step_col = (xf_max - xf_min) / max(out_col, 1)
        x_vals = np.linspace(xf_min + 0.5 * step_col, xf_max - 0.5 * step_col, out_col, dtype=np.float32)
        y_vals = np.linspace(yf_max - 0.5 * step_row, yf_min + 0.5 * step_row, out_row, dtype=np.float32)[::-1]
        x_grid, y_grid = np.meshgrid(x_vals, y_vals)
        xy_grid = np.vstack((x_grid.ravel(), y_grid.ravel()))
        uv_grid = _ground_to_image(xy_grid, self.camera_info)
        map_x = uv_grid[0, :].reshape((out_row, out_col)).astype(np.float32)
        map_y = uv_grid[1, :].reshape((out_row, out_col)).astype(np.float32)
        return map_x, map_y

    def transform(self, rgb_image: np.ndarray) -> np.ndarray:
        return cv2.remap(
            rgb_image,
            self.map_x,
            self.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
