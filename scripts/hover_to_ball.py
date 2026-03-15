#!/usr/bin/env python3
import os
import time
import json
import numpy as np
import cv2
import pyrealsense2 as rs
from xarm.wrapper import XArmAPI

W, H, FPS = 640, 480, 30

HSV_PATH = os.path.join(os.getcwd(), "hsv_red.json")
T_PATH   = os.path.join(os.getcwd(), "data", "calibration", "T_base_cam.npy")

# Depth sanity (D435i)
MIN_DEPTH_M = 0.16
MAX_DEPTH_M = 2.00

# Mask-depth robustness
DEPTH_MEDIAN_MIN_PIXELS = 120
MAX_SAMPLES_FROM_MASK   = 700

# Stability
STABLE_FRAMES_REQUIRED  = 8
STABLE_POS_STD_MM       = 12.0

# Robot motion
SPEED = 20
ACC   = 50

# Z strategy (mm)
APPROACH_Z_MM = 120.0
HOVER_Z_MM    = 40.0
GRASP_CLEARANCE_MM = 10.0  # ~1.0 cm

# Safety clamps (mm)
MIN_BASE_Z_MM = 120.0
MAX_BASE_Z_MM = 800.0

# IMPORTANT: base XYZ sanity window.
# If your calibration is correct, you should see something like x~200..650, y~-400..400, z~150..700.
BASE_X_MIN, BASE_X_MAX = 150.0, 800.0
BASE_Y_MIN, BASE_Y_MAX = -600.0, 600.0
BASE_Z_MIN, BASE_Z_MAX = 120.0, 900.0


def load_hsv_params(path):
    with open(path, "r") as f:
        cfg = json.load(f)
    p = cfg.get("params", cfg)
    if "min_area" not in p:
        p["min_area"] = 150
    return p


def make_red_mask(hsv_img, p):
    lower1 = np.array([p["H1_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper1 = np.array([p["H1_max"], p["S_max"], p["V_max"]], dtype=np.uint8)
    lower2 = np.array([p["H2_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper2 = np.array([p["H2_max"], p["S_max"], p["V_max"]], dtype=np.uint8)

    mask = cv2.inRange(hsv_img, lower1, upper1) | cv2.inRange(hsv_img, lower2, upper2)

    k = int(p.get("median_blur", 7))
    if k % 2 == 0:
        k += 1
    if k >= 3:
        mask = cv2.medianBlur(mask, k)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def detect_center_and_mask(color_bgr, hsv_params):
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
    mask = make_red_mask(hsv, hsv_params)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask, 0.0

    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    min_area = float(hsv_params.get("min_area", 150))
    if area < min_area:
        return None, mask, area

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None, mask, area

    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])
    return (u, v), mask, area


def build_realsense_pipeline():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipeline.start(config)

    align = rs.align(rs.stream.color)

    # DO NOT decimate depth (keeps depth same resolution as mask).
    spat = rs.spatial_filter()
    spat.set_option(rs.option.filter_smooth_alpha, 0.5)
    spat.set_option(rs.option.filter_smooth_delta, 20)
    spat.set_option(rs.option.holes_fill, 3)

    temp = rs.temporal_filter()
    temp.set_option(rs.option.filter_smooth_alpha, 0.4)
    temp.set_option(rs.option.filter_smooth_delta, 20)

    hole = rs.hole_filling_filter(2)

    return pipeline, align, (spat, temp, hole)


def apply_depth_filters(depth_frame, filters):
    spat, temp, hole = filters
    depth = spat.process(depth_frame)
    depth = temp.process(depth)
    depth = hole.process(depth)
    return depth.as_depth_frame()


def robust_depth_from_mask(depth_frame, mask, max_samples=700):
    dw = depth_frame.get_width()
    dh = depth_frame.get_height()

    ys, xs = np.where(mask > 0)
    n = len(xs)
    if n < DEPTH_MEDIAN_MIN_PIXELS:
        return 0.0

    step = max(1, n // max_samples)
    xs = xs[::step]
    ys = ys[::step]

    vals = []
    for u, v in zip(xs, ys):
        u = int(u); v = int(v)
        if u < 0 or v < 0 or u >= dw or v >= dh:
            continue
        d = float(depth_frame.get_distance(u, v))
        if d > 0:
            vals.append(d)

    if not vals:
        return 0.0

    return float(np.median(vals))


def cam_to_base(T_base_cam, cam_xyz):
    p = np.array([cam_xyz[0], cam_xyz[1], cam_xyz[2], 1.0], dtype=np.float64)
    b = T_base_cam @ p
    return b[:3]


def force_ready(arm):
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(True)
    arm.set_state(4)  # stop
    time.sleep(0.5)
    arm.set_mode(0)
    time.sleep(0.2)
    arm.set_state(0)  # ready
    time.sleep(0.6)
    return arm.get_state(), arm.get_err_warn_code()


def safe_set_position(arm, x_mm, y_mm, z_mm, rpy_deg, speed=SPEED, acc=ACC, wait=True):
    z_mm = float(np.clip(z_mm, MIN_BASE_Z_MM, MAX_BASE_Z_MM))
    r, p, y = rpy_deg
    ret = arm.set_position(
        x=float(x_mm), y=float(y_mm), z=float(z_mm),
        roll=float(r), pitch=float(p), yaw=float(y),
        speed=float(speed), mvacc=float(acc), wait=bool(wait)
    )
    return ret, z_mm


def main():
    arm_ip = os.environ.get("ARM_IP", "").strip()
    if not arm_ip:
        raise RuntimeError("ARM_IP not set. export ARM_IP=192.168.1.229")

    hsv_params = load_hsv_params(HSV_PATH)
    T_base_cam = np.load(T_PATH)

    print("Loaded HSV:", HSV_PATH)
    print("Loaded T_base_cam:", T_PATH)
    print("min_area:", hsv_params.get("min_area", 150))

    pipeline, align, filters = build_realsense_pipeline()

    arm = XArmAPI(arm_ip)
    arm.connect()

    # initial force ready
    st, ew = force_ready(arm)
    print("After reset: STATE:", st, "ERR/WARN:", ew)

    code, pose = arm.get_position(is_radian=False)
    if code != 0:
        raise RuntimeError("get_position failed")
    keep_rpy = (float(pose[3]), float(pose[4]), float(pose[5]))
    print("Keeping RPY (deg):", keep_rpy)

    stable_hist = []

    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            depth_frame = apply_depth_filters(depth_frame, filters)

            color = np.asanyarray(color_frame.get_data())
            center, mask, area = detect_center_and_mask(color, hsv_params)

            if center is None:
                stable_hist.clear()
                cv2.putText(color, f"NO DETECTION area={area:.0f} (min={hsv_params.get('min_area',150)})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.imshow("RGB", color)
                cv2.imshow("Mask", mask)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
                continue

            d = robust_depth_from_mask(depth_frame, mask, max_samples=MAX_SAMPLES_FROM_MASK)
            if d <= 0 or d < MIN_DEPTH_M or d > MAX_DEPTH_M:
                stable_hist.clear()
                cv2.putText(color, f"DEPTH INVALID (d={d:.3f}m)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.circle(color, center, 10, (0, 255, 0), 2)
                cv2.imshow("RGB", color)
                cv2.imshow("Mask", mask)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
                continue

            u, v = center
            intr = color_frame.profile.as_video_stream_profile().intrinsics
            Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [u, v], d)
            cam_xyz = np.array([Xc, Yc, Zc], dtype=np.float64)

            base_xyz = cam_to_base(T_base_cam, cam_xyz)
            ball_mm = base_xyz * 1000.0

            stable_hist.append(ball_mm.copy())
            if len(stable_hist) > STABLE_FRAMES_REQUIRED:
                stable_hist = stable_hist[-STABLE_FRAMES_REQUIRED:]

            is_stable = False
            if len(stable_hist) >= STABLE_FRAMES_REQUIRED:
                P = np.vstack(stable_hist)
                std = P.std(axis=0)
                std_norm = float(np.linalg.norm(std))
                is_stable = (std_norm < STABLE_POS_STD_MM)

            # overlay
            cv2.circle(color, (u, v), 10, (0,255,0), 2)
            cv2.putText(color, f"area={area:.0f} d={d:.3f}m stable={is_stable}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(color, f"Ball base XYZ (mm): ({ball_mm[0]:.1f}, {ball_mm[1]:.1f}, {ball_mm[2]:.1f})",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(color, "SPACE: move  |  q: quit",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            if key == 32:
                if not is_stable:
                    print("[WARN] Not stable yet. Hold still and try again.")
                    continue

                P = np.vstack(stable_hist)
                ball_mm_use = np.median(P, axis=0)

                x_mm = float(ball_mm_use[0])
                y_mm = float(ball_mm_use[1])
                z_mm = float(ball_mm_use[2])

                # Sanity: if calibration/camera pose is wrong, refuse to move
                if not (BASE_X_MIN <= x_mm <= BASE_X_MAX and BASE_Y_MIN <= y_mm <= BASE_Y_MAX and BASE_Z_MIN <= z_mm <= BASE_Z_MAX):
                    print("\n[REFUSE] Base XYZ looks wrong -> camera pose != calibration pose.")
                    print("Ball base XYZ (mm):", (x_mm, y_mm, z_mm))
                    print("Fix: put camera back to the SAME rigid mount as calibration OR redo calibration.")
                    continue

                approach_z = z_mm + APPROACH_Z_MM
                hover_z    = z_mm + HOVER_Z_MM
                grasp_z    = z_mm + GRASP_CLEARANCE_MM

                print("\nBefore move: STATE:", arm.get_state(), "ERR/WARN:", arm.get_err_warn_code())
                st, ew = force_ready(arm)
                print("Forced READY: STATE:", st, "ERR/WARN:", ew)

                print("Ball base XYZ (mm):", (x_mm, y_mm, z_mm))
                print("Approach target (mm):", (x_mm, y_mm, approach_z))
                print("Hover target (mm):   ", (x_mm, y_mm, hover_z))
                print("Grasp target (mm):   ", (x_mm, y_mm, grasp_z))
                print("Keeping RPY (deg):", keep_rpy)

                ret1, az = safe_set_position(arm, x_mm, y_mm, approach_z, keep_rpy)
                print("approach ret:", ret1, "z_used:", az)
                if ret1 != 0:
                    print("[FAIL] approach rejected -> not moving.")
                    continue

                ret2, hz = safe_set_position(arm, x_mm, y_mm, hover_z, keep_rpy)
                print("hover ret:", ret2, "z_used:", hz)
                if ret2 != 0:
                    print("[FAIL] hover rejected -> not moving.")
                    continue

                ret3, gz = safe_set_position(arm, x_mm, y_mm, grasp_z, keep_rpy)
                print("descend ret:", ret3, "z_used:", gz)
                if ret3 != 0:
                    print("[FAIL] descend rejected -> not moving.")
                    continue

                print("[OK] Motion succeeded (approach/hover/descend).")

    finally:
        try:
            pipeline.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()
        try:
            arm.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
