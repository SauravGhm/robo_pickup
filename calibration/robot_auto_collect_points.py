# calibration/robot_auto_collect_points.py
import os
import sys
import json
import time
import csv
from pathlib import Path

import numpy as np
import cv2
import pyrealsense2 as rs

from utils.logger import new_run, write_meta, now
from robot.pose_library import POSES_DEG

# ---------- Defaults (can be overridden by hsv_red.json) ----------
W, H, FPS = 640, 480, 30

ROOT = Path(__file__).resolve().parents[1]  # ~/xarm_apple_pickup
HSV_CFG_PATH = Path(os.environ.get("HSV_CFG", str(ROOT / "hsv_red.json")))

DATA_DIR = ROOT / "data" / "calibration"
CAM_NPY = DATA_DIR / "cam_points.npy"
ARM_NPY = DATA_DIR / "arm_points.npy"

# ---- capture rules ----
TARGET_CAPTURES = 12
MIN_ARM_MOVE = 0.03          # meters (3 cm) duplication prevention
SETTLE_SECONDS = 1.0         # wait after motion completes
CAM_WINDOW = 20              # frames used for median point
CAM_STD_MAX = 0.006          # meters (6 mm) stability threshold (norm std)
DETECT_TIMEOUT_S = 8.0        # seconds per pose to find a stable point

# ---- motion rules ----
SPEED = 10                   # slow
ACC = 100                    # conservative
WAIT_TIMEOUT = 15            # seconds per motion

# ---------- Simple CSV logger (avoids header mismatch issues) ----------
def append_csv(path: Path, row: dict, fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fieldnames})


# ---------- Load HSV config ----------
def load_hsv_config():
    if not HSV_CFG_PATH.exists():
        print(f"[WARN] HSV config not found at: {HSV_CFG_PATH}")
        print("       Using built-in defaults. (Better: run vision/hsb_tuning.py and press 's')")
        return None

    with open(HSV_CFG_PATH, "r") as f:
        cfg = json.load(f)

    params = cfg.get("params", {})
    return {
        "device_index": int(cfg.get("device_index", 6)),
        "width": int(cfg.get("width", W)),
        "height": int(cfg.get("height", H)),
        "fps": int(cfg.get("fps", FPS)),
        "H1_min": int(params.get("H1_min", 0)),
        "H1_max": int(params.get("H1_max", 10)),
        "H2_min": int(params.get("H2_min", 170)),
        "H2_max": int(params.get("H2_max", 180)),
        "S_min": int(params.get("S_min", 120)),
        "S_max": int(params.get("S_max", 255)),
        "V_min": int(params.get("V_min", 70)),
        "V_max": int(params.get("V_max", 255)),
        "median_blur": int(params.get("median_blur", 7)),
        "min_area": int(params.get("min_area", 800)),
    }


# ---------- Vision: detect red center using tuned thresholds ----------
def detect_red_center(color_bgr, hsv_cfg):
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)

    lower1 = np.array([hsv_cfg["H1_min"], hsv_cfg["S_min"], hsv_cfg["V_min"]], dtype=np.uint8)
    upper1 = np.array([hsv_cfg["H1_max"], hsv_cfg["S_max"], hsv_cfg["V_max"]], dtype=np.uint8)
    lower2 = np.array([hsv_cfg["H2_min"], hsv_cfg["S_min"], hsv_cfg["V_min"]], dtype=np.uint8)
    upper2 = np.array([hsv_cfg["H2_max"], hsv_cfg["S_max"], hsv_cfg["V_max"]], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    k = max(1, int(hsv_cfg.get("median_blur", 7)))
    if k % 2 == 0:
        k += 1
    if k > 1:
        mask = cv2.medianBlur(mask, k)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask, 0

    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < float(hsv_cfg.get("min_area", 800)):
        return None, mask, area

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None, mask, area

    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])
    return (u, v), mask, area


def robust_depth(depth_frame, u, v, w, h, win=3):
    d = float(depth_frame.get_distance(u, v))
    if d > 0:
        return d
    vals = []
    for du in range(-win, win + 1):
        for dv in range(-win, win + 1):
            uu, vv = u + du, v + dv
            if 0 <= uu < w and 0 <= vv < h:
                dd = float(depth_frame.get_distance(uu, vv))
                if dd > 0:
                    vals.append(dd)
    return float(np.median(vals)) if vals else 0.0


def show_overlay(color, mask, text):
    cv2.putText(color, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("RGB (robot auto)", color)
    cv2.imshow("Mask (robot auto)", mask)


def wait_cam_point(pipeline, align, hsv_cfg, w, h):
    """
    Wait until:
      - red object detected
      - deprojected cam xyz stable for CAM_WINDOW frames (std norm < CAM_STD_MAX)
    Returns: (cam_xyz_median, last_color, last_mask) or (None, last_color, last_mask)
    """
    cam_hist = []
    last_color, last_mask = None, None

    t0 = time.time()
    while True:
        if (time.time() - t0) > DETECT_TIMEOUT_S:
            return None, last_color, last_mask

        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue

        color = np.asanyarray(color_frame.get_data())
        center, mask, area = detect_red_center(color, hsv_cfg)
        last_color, last_mask = color, mask

        if center is None:
            cam_hist.clear()
            show_overlay(color, mask, f"NO DETECTION (area={area:.0f}) - adjust lighting/ball")
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return None, last_color, last_mask
            continue

        u, v = center
        d = robust_depth(depth_frame, u, v, w, h)
        if d <= 0:
            cam_hist.clear()
            show_overlay(color, mask, "DEPTH INVALID - move ball slightly / avoid glare")
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return None, last_color, last_mask
            continue

        intr = color_frame.profile.as_video_stream_profile().intrinsics
        Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [u, v], d)
        xyz = np.array([Xc, Yc, Zc], dtype=np.float64)

        cam_hist.append(xyz)
        if len(cam_hist) > CAM_WINDOW:
            cam_hist = cam_hist[-CAM_WINDOW:]

        status = f"DETECTED area={area:.0f} u,v=({u},{v}) xyz=({Xc:.3f},{Yc:.3f},{Zc:.3f})"
        if len(cam_hist) >= CAM_WINDOW:
            C = np.vstack(cam_hist)
            std = C.std(axis=0)
            std_norm = float(np.linalg.norm(std))
            status += f" std_norm={std_norm:.4f}"
            if std_norm < CAM_STD_MAX:
                med = np.median(C, axis=0)
                show_overlay(color, mask, status + " STABLE ✅")
                cv2.waitKey(1)
                return med, last_color, last_mask

        show_overlay(color, mask, status + " STABILIZING…")
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return None, last_color, last_mask


# ---------- Arm helpers ----------
def get_arm():
    arm_ip = os.environ.get("ARM_IP", "").strip()
    if not arm_ip:
        raise RuntimeError("ARM_IP not set. Use: export ARM_IP=192.168.1.229")

    try:
        from xarm.wrapper import XArmAPI
    except Exception as e:
        raise RuntimeError(
            "Could not import xarm. Make sure you activated the venv and installed xArm Python SDK.\n"
            f"sys.executable={sys.executable}\nerror={e}"
        )

    arm = XArmAPI(arm_ip)
    arm.connect()

    # conservative reset/init
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(True)
    arm.set_mode(0)   # position control
    arm.set_state(0)  # ready
    time.sleep(0.3)

    return arm


def read_arm_tcp_m(arm):
    code, pose = arm.get_position(is_radian=False)
    if code != 0 or pose is None or len(pose) < 3:
        raise RuntimeError(f"get_position failed: code={code}, pose={pose}")
    return np.array([pose[0], pose[1], pose[2]], dtype=np.float64) / 1000.0


def read_arm_joints_deg(arm):
    code, ang = arm.get_servo_angle(is_radian=False)
    if code != 0 or ang is None:
        raise RuntimeError(f"get_servo_angle failed: code={code}, ang={ang}")
    return np.array(ang, dtype=np.float64)


def move_to_pose_deg(arm, joints_deg, speed=SPEED, acc=ACC, timeout=WAIT_TIMEOUT):
    # returns (ok: bool, err_code: int)
    ret = arm.set_servo_angle(angle=joints_deg, is_radian=False, speed=speed, mvacc=acc, wait=True, timeout=timeout)
    # After a motion, always check controller error state
    _, ew = arm.get_err_warn_code()
    err = int(ew[0]) if ew and len(ew) > 0 else 0
    if ret != 0 or err != 0:
        return False, err
    return True, 0


def save_points(cam_pts, arm_pts):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(CAM_NPY), np.asarray(cam_pts, dtype=np.float64))
    np.save(str(ARM_NPY), np.asarray(arm_pts, dtype=np.float64))


def main():
    print("\n=== ROBOT AUTO POSE + AUTO CAPTURE (HARDWARE) ===")
    print("This WILL move the real arm through predefined joint poses.")
    print("Press 'q' in the OpenCV window to quit early.\n")

    hsv_cfg = load_hsv_config() or {
        "device_index": 6, "width": W, "height": H, "fps": FPS,
        "H1_min": 0, "H1_max": 10, "H2_min": 170, "H2_max": 180,
        "S_min": 120, "S_max": 255, "V_min": 70, "V_max": 255,
        "median_blur": 7, "min_area": 800
    }

    w, h, fps = hsv_cfg["width"], hsv_cfg["height"], hsv_cfg["fps"]

    paths = new_run(tag="calibration_robot_auto")
    write_meta(paths.meta_path, {
        "stage": "calibration_robot_auto",
        "python": sys.executable,
        "hsv_cfg_path": str(HSV_CFG_PATH),
        "hsv_cfg": hsv_cfg,
        "rules": {
            "TARGET_CAPTURES": TARGET_CAPTURES,
            "MIN_ARM_MOVE": MIN_ARM_MOVE,
            "CAM_WINDOW": CAM_WINDOW,
            "CAM_STD_MAX": CAM_STD_MAX,
            "SETTLE_SECONDS": SETTLE_SECONDS,
            "SPEED": SPEED,
            "ACC": ACC,
            "DETECT_TIMEOUT_S": DETECT_TIMEOUT_S,
        },
        "poses": [name for name, _ in POSES_DEG],
    })

    calib_csv = Path(paths.run_dir) / "calib_pairs.csv"
    fields = ["t", "pair_id", "pose_name", "Xc", "Yc", "Zc", "Xb", "Yb", "Zb", "note"]

    cam_pts, arm_pts = [], []
    last_arm_tcp = None

    arm = get_arm()
    print("Connected to xArm (control enabled).")
    print("Using HSV config:", hsv_cfg)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)

    try:
        profile = pipeline.start(config)
    except Exception as e:
        raise RuntimeError(
            "RealSense could not start (device busy). Close any ffplay/OpenCV windows/other scripts using the camera and retry.\n"
            f"Error: {e}"
        )

    align = rs.align(rs.stream.color)

    try:
        pose_index = 0
        while len(cam_pts) < TARGET_CAPTURES:
            name, joints = POSES_DEG[pose_index % len(POSES_DEG)]
            pose_index += 1

            print(f"\n[MOVE] {name} -> joints(deg)={joints}")
            ok, err = move_to_pose_deg(arm, joints)

            if not ok:
                print(f"[MOVE FAIL] ret/error. Controller err={err}")
                if err == 23:
                    print(">>> ERROR 23 = Joint angle exceeded limit. STOPPING for safety.")
                    print(">>> Fix: choose safer poses in robot/pose_library.py or move to a safer configuration manually, then retry.")
                    break
                # try continue for non-23 errors
                continue

            time.sleep(SETTLE_SECONDS)

            cam_med, _, _ = wait_cam_point(pipeline, align, hsv_cfg, w, h)
            if cam_med is None:
                print("[NO STABLE POINT] Timed out at this pose. Trying next pose.")
                continue

            arm_tcp = read_arm_tcp_m(arm)

            if last_arm_tcp is not None:
                dist = float(np.linalg.norm(arm_tcp - last_arm_tcp))
                if dist < MIN_ARM_MOVE:
                    print(f"[SKIP] duplicate-ish TCP (moved {dist:.3f} m < {MIN_ARM_MOVE} m). Next pose.")
                    continue

            cam_pts.append(cam_med.tolist())
            arm_pts.append(arm_tcp.tolist())
            save_points(cam_pts, arm_pts)
            last_arm_tcp = arm_tcp.copy()

            row = {
                "t": now(),
                "pair_id": len(cam_pts) - 1,
                "pose_name": name,
                "Xc": float(cam_med[0]), "Yc": float(cam_med[1]), "Zc": float(cam_med[2]),
                "Xb": float(arm_tcp[0]), "Yb": float(arm_tcp[1]), "Zb": float(arm_tcp[2]),
                "note": "robot_auto"
            }
            append_csv(calib_csv, row, fields)

            print(f"[CAPTURED #{len(cam_pts)-1}] Cam=({cam_med[0]:.3f},{cam_med[1]:.3f},{cam_med[2]:.3f}) m  "
                  f"ArmBaseTCP=({arm_tcp[0]:.3f},{arm_tcp[1]:.3f},{arm_tcp[2]:.3f}) m")

        print("\nSaved:")
        print(f"  {CAM_NPY}")
        print(f"  {ARM_NPY}")
        print(f"  {calib_csv}")
        print("\nNext:")
        print("  python3 -m calibration.calibrate_cam_to_arm")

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
