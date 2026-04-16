from __future__ import annotations

import argparse
import time

import numpy as np
import pybullet as p

from sim.lane_pd_follower import LanePdFollower, PdConfig
from sim.race_env import RaceSimEnv, SimConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyBullet differential-drive race car environment.")
    parser.add_argument("--gui", dest="gui", action="store_true", help="Run with GUI (default).")
    parser.add_argument("--headless", dest="gui", action="store_false", help="Run without GUI.")
    parser.set_defaults(gui=True)
    parser.add_argument("--seconds", type=float, default=20.0, help="Simulation duration in seconds.")
    parser.add_argument("--linear", type=float, default=0.0, help="Initial linear velocity command (m/s).")
    parser.add_argument("--angular", type=float, default=0.0, help="Initial angular velocity command (rad/s).")
    parser.add_argument("--no-views", action="store_true", help="Disable perception preview windows.")
    parser.add_argument(
        "--debug-camera",
        choices=["manual", "free", "topdown"],
        default="manual",
        help="PyBullet main view initialization mode.",
    )
    parser.add_argument(
        "--camera-target",
        choices=["car", "map"],
        default="car",
        help="Initial debug camera target center.",
    )
    parser.add_argument(
        "--no-camera-follow",
        action="store_true",
        help="Disable continuous camera-center follow when target is car.",
    )
    parser.add_argument("--view-width", type=int, default=640, help="Original view width.")
    parser.add_argument("--view-height", type=int, default=360, help="Original view height.")
    parser.add_argument("--ipm-width", type=int, default=640, help="IPM view width.")
    parser.add_argument("--ipm-height", type=int, default=360, help="IPM view height.")
    parser.add_argument(
        "--disable-ipm",
        action="store_true",
        help="Disable IPM preview and controls.",
    )
    parser.add_argument(
        "--disable-auto-pd",
        action="store_true",
        help="Disable HSV+IPM+PD auto driving and use fixed cmd_vel.",
    )
    parser.add_argument(
        "--auto-speed",
        type=float,
        default=None,
        help="Legacy alias of --auto-max-speed for auto PD mode (m/s).",
    )
    parser.add_argument("--auto-max-speed", type=float, default=2, help="Maximum speed for auto PD mode (m/s).")
    parser.add_argument("--auto-min-speed", type=float, default=0.25, help="Minimum speed for auto PD mode (m/s).")
    parser.add_argument("--pd-kp", type=float, default=1.9, help="PD Kp for lane following.")
    parser.add_argument("--pd-kd", type=float, default=0.30, help="PD Kd for lane following.")
    parser.add_argument("--pd-max-wz", type=float, default=3.2, help="Max angular speed in auto mode (rad/s).")
    parser.add_argument(
        "--turn-slowdown-gain",
        type=float,
        default=0.65,
        help="How much to slow down in turns (0~1, larger means slower in turns).",
    )
    parser.add_argument(
        "--turn-slowdown-wz-ref",
        type=float,
        default=1.2,
        help="Angular speed reference for turn slowdown (rad/s).",
    )
    parser.add_argument(
        "--speed-smooth-alpha",
        type=float,
        default=0.35,
        help="Speed command smoothing factor (0~1).",
    )
    parser.add_argument("--max-accel", type=float, default=3.5, help="Speed ramp-up limit (m/s^2).")
    parser.add_argument("--max-decel", type=float, default=6.0, help="Speed ramp-down limit (m/s^2).")
    parser.add_argument(
        "--lookahead-slowdown-gain",
        type=float,
        default=0.55,
        help="Slowdown gain from lookahead centerline offset (0~1).",
    )
    parser.add_argument(
        "--lookahead-ref",
        type=float,
        default=0.30,
        help="Normalized lookahead offset reference for slowdown/steering.",
    )
    parser.add_argument(
        "--lookahead-steer-gain",
        type=float,
        default=1.10,
        help="Lookahead feedforward steering gain.",
    )
    parser.add_argument(
        "--target-long-edge-m",
        type=float,
        default=12.0,
        help="Auto-scale map so its longer image edge maps to this world size in meters.",
    )
    parser.add_argument(
        "--pixels-per-meter",
        type=float,
        default=None,
        help="Explicit map scale; if omitted, auto-detected from image size.",
    )
    parser.add_argument(
        "--renderer",
        choices=["tiny", "opengl"],
        default="tiny",
        help="Camera renderer type.",
    )
    return parser.parse_args()


def _noop(_: int) -> None:
    return


def _ensure_ipm_controls(cv2) -> None:
    cv2.namedWindow("IPM Controls", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("IPM Controls", 380, 180)
    cv2.createTrackbar("Top Width %", "IPM Controls", 43, 100, _noop)
    cv2.createTrackbar("Bottom Width %", "IPM Controls", 97, 100, _noop)
    cv2.createTrackbar("Trapezoid H %", "IPM Controls", 40, 100, _noop)


def _read_ipm_controls(cv2) -> tuple[int, int, int]:
    top_pct = max(5, cv2.getTrackbarPos("Top Width %", "IPM Controls"))
    bottom_pct = max(5, cv2.getTrackbarPos("Bottom Width %", "IPM Controls"))
    height_pct = max(10, cv2.getTrackbarPos("Trapezoid H %", "IPM Controls"))
    if top_pct > bottom_pct:
        top_pct = bottom_pct
        cv2.setTrackbarPos("Top Width %", "IPM Controls", top_pct)
    return top_pct, bottom_pct, height_pct


def _compute_ipm_from_trapezoid(
    rgb: np.ndarray,
    out_w: int,
    out_h: int,
    top_pct: int,
    bottom_pct: int,
    height_pct: int,
    cv2,
) -> tuple[np.ndarray, np.ndarray]:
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
    ipm = cv2.warpPerspective(
        rgb,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return ipm, src


def main() -> None:
    args = parse_args()
    renderer = p.ER_TINY_RENDERER if args.renderer == "tiny" else p.ER_BULLET_HARDWARE_OPENGL
    enable_ipm = not args.disable_ipm
    auto_pd = not args.disable_auto_pd
    need_ipm = enable_ipm or auto_pd

    show_views = args.gui and (not args.no_views)
    cv2 = None
    if show_views or enable_ipm or auto_pd:
        try:
            import cv2 as _cv2

            cv2 = _cv2
        except ImportError:
            if auto_pd:
                raise RuntimeError("opencv-python is required for auto PD mode.")
            show_views = False
            enable_ipm = False
            print("opencv-python not installed, preview windows disabled.")

    env = RaceSimEnv(
        SimConfig(
            gui=args.gui,
            pixels_per_meter=args.pixels_per_meter,
            target_long_edge_m=args.target_long_edge_m,
            debug_camera_mode=args.debug_camera,
            debug_camera_target=args.camera_target,
            follow_car_camera_center=(not args.no_camera_follow),
        )
    )
    if args.auto_max_speed is not None:
        auto_max_speed = args.auto_max_speed
    elif args.auto_speed is not None:
        auto_max_speed = args.auto_speed
    else:
        auto_max_speed = args.linear if args.linear > 0.0 else 5.0
    auto_max_speed = max(0.05, float(auto_max_speed))
    auto_min_speed = min(max(0.0, float(args.auto_min_speed)), auto_max_speed)
    print(
        f"map_px={env.map.width_px}x{env.map.height_px} "
        f"map_m={env.map.width_m:.2f}x{env.map.height_m:.2f} "
        f"ppm={env.map.pixels_per_meter:.3f} gui={args.gui} auto_pd={auto_pd} "
        f"speed=[{auto_min_speed:.3f},{auto_max_speed:.3f}]"
    )
    if not auto_pd:
        env.set_cmd_vel(args.linear, args.angular)

    steps = int(args.seconds / env.config.timestep)
    last_print = time.time()
    view_counter = 0
    ipm_controls_ready = False
    control_period_steps = 2
    follower = None
    if auto_pd:
        follower = LanePdFollower(
            pd_cfg=PdConfig(
                max_speed=auto_max_speed,
                min_speed=auto_min_speed,
                kp=args.pd_kp,
                kd=args.pd_kd,
                max_wz=args.pd_max_wz,
                turn_slowdown_gain=args.turn_slowdown_gain,
                turn_slowdown_wz_ref=args.turn_slowdown_wz_ref,
                lookahead_slowdown_gain=args.lookahead_slowdown_gain,
                lookahead_ref=args.lookahead_ref,
                lookahead_steer_gain=args.lookahead_steer_gain,
                speed_smooth_alpha=args.speed_smooth_alpha,
                max_accel=args.max_accel,
                max_decel=args.max_decel,
            )
        )
    last_auto = {"v": args.linear, "w": args.angular, "err": 0.0, "valid": False}

    try:
        if show_views and cv2 is not None:
            cv2.namedWindow("1 - Original", cv2.WINDOW_NORMAL)
            if enable_ipm:
                cv2.namedWindow("2 - IPM", cv2.WINDOW_NORMAL)
        for i in range(steps):
            state = env.step(n_substeps=1, sleep_if_gui=True)

            if i % control_period_steps == 0:
                first = env.get_first_person_image(width=args.view_width, height=args.view_height, renderer=renderer)
                raw = first["rgb"]
                raw_show = raw.copy()
                ipm = None
                src_quad = None
                auto_dbg = None
                if need_ipm:
                    if (show_views and cv2 is not None) and (not ipm_controls_ready):
                        _ensure_ipm_controls(cv2)
                        ipm_controls_ready = True
                    if enable_ipm and (show_views and cv2 is not None) and ipm_controls_ready:
                        top_pct, bottom_pct, height_pct = _read_ipm_controls(cv2)
                    else:
                        top_pct, bottom_pct, height_pct = 43, 97, 40
                    ipm, src_quad = _compute_ipm_from_trapezoid(
                        rgb=raw,
                        out_w=args.ipm_width,
                        out_h=args.ipm_height,
                        top_pct=top_pct,
                        bottom_pct=bottom_pct,
                        height_pct=height_pct,
                        cv2=cv2,
                    )
                    if auto_pd and follower is not None:
                        dt_control = env.config.timestep * control_period_steps
                        cmd, auto_dbg = follower.update(ipm, dt=dt_control)
                        env.set_cmd_vel(cmd.linear_x, cmd.angular_z)
                        last_auto = {
                            "v": cmd.linear_x,
                            "w": cmd.angular_z,
                            "err": auto_dbg["error"],
                            "valid": auto_dbg["valid"],
                        }
                    if show_views and cv2 is not None:
                        if enable_ipm and src_quad is not None:
                            pts = src_quad.astype(np.int32).reshape((-1, 1, 2))
                            cv2.polylines(raw_show, [pts], True, (255, 255, 0), 2)
                            cv2.putText(
                                raw_show,
                                f"T{top_pct}% B{bottom_pct}% H{height_pct}%",
                                (12, 58),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (255, 255, 0),
                                2,
                            )
                        if enable_ipm and ipm is not None:
                            ipm_show = ipm.copy()
                        else:
                            ipm_show = None
                        if ipm_show is not None and auto_dbg is not None:
                            overlay = np.zeros_like(ipm_show)
                            overlay[:, :, 0] = auto_dbg["blue_mask"]
                            overlay[:, :, 1] = auto_dbg["yellow_mask"]
                            ipm_show = cv2.addWeighted(ipm_show, 0.75, overlay, 0.5, 0.0)
                            for x, y in auto_dbg["left_samples"]:
                                cv2.circle(ipm_show, (int(x), int(y)), 2, (255, 255, 0), -1)
                            for x, y in auto_dbg["right_samples"]:
                                cv2.circle(ipm_show, (int(x), int(y)), 2, (0, 255, 255), -1)
                            if auto_dbg["left_x"] is not None:
                                cv2.line(
                                    ipm_show,
                                    (int(auto_dbg["left_x"]), int(0.45 * args.ipm_height)),
                                    (int(auto_dbg["left_x"]), args.ipm_height - 1),
                                    (255, 255, 0),
                                    1,
                                )
                            if auto_dbg["right_x"] is not None:
                                cv2.line(
                                    ipm_show,
                                    (int(auto_dbg["right_x"]), int(0.45 * args.ipm_height)),
                                    (int(auto_dbg["right_x"]), args.ipm_height - 1),
                                    (0, 255, 255),
                                    1,
                                )
                            cv2.line(
                                ipm_show,
                                (int(auto_dbg["center_x"]), int(0.45 * args.ipm_height)),
                                (int(auto_dbg["center_x"]), args.ipm_height - 1),
                                (0, 255, 0),
                                2,
                            )
                            cv2.line(
                                ipm_show,
                                (args.ipm_width // 2, int(0.45 * args.ipm_height)),
                                (args.ipm_width // 2, args.ipm_height - 1),
                                (255, 255, 255),
                                1,
                            )
                            cv2.putText(
                                ipm_show,
                                f"e={auto_dbg['error']:+.3f} v={last_auto['v']:.2f} w={last_auto['w']:.2f}",
                                (12, 54),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 255, 0),
                                2,
                            )
                        if ipm_show is not None:
                            cv2.putText(ipm_show, "IPM View", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                            cv2.imshow("2 - IPM", cv2.cvtColor(ipm_show, cv2.COLOR_RGB2BGR))

                if show_views and cv2 is not None:
                    cv2.putText(raw_show, "Original View", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow("1 - Original", cv2.cvtColor(raw_show, cv2.COLOR_RGB2BGR))
                    if view_counter == 0:
                        cv2.moveWindow("1 - Original", 20, 70)
                        if enable_ipm:
                            cv2.moveWindow("2 - IPM", 20, 470)
                            cv2.moveWindow("IPM Controls", 700, 70)
                    view_counter += 1
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

            now = time.time()
            if now - last_print > 1.0:
                print(
                    f"x={state['x']:.3f} y={state['y']:.3f} yaw={state['yaw']:.3f} "
                    f"vx={state['vx']:.3f} wz={state['wz']:.3f} "
                    f"cmd_v={last_auto['v']:.3f} cmd_w={last_auto['w']:.3f} err={last_auto['err']:+.3f}"
                )
                last_print = now
    finally:
        if show_views and cv2 is not None:
            cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
