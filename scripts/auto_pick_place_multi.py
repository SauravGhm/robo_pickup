#!/usr/bin/env python3
import os
import sys
import time
import json
import select
from collections import deque
from enum import Enum

import numpy as np
import cv2
import pyrealsense2 as rs
from xarm.wrapper import XArmAPI

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from utils.tracker import SimpleXYTracker
from vision.detectors import HSVRedDetector, YOLODetector

# ----------------------------
# Camera + calibration
# ----------------------------
W, H, FPS = 640, 480, 30
HSV_PATH = os.path.join(ROOT, "hsv_red.json")
T_BASE_CAM_PATH = os.path.join(ROOT, "data", "calibration", "T_base_cam.npy")
T_TCP_CAM_PATH = os.path.join(ROOT, "data", "calibration", "T_tcp_cam.npy")
FIX_PATH = os.path.join(ROOT, "data", "calibration", "pose_fix.json")
ARM_IP_CACHE_PATH = os.path.join(ROOT, "data", "calibration", "last_arm_ip.txt")

# ----------------------------
# ArUco box marker (preferred)
# ----------------------------
USE_ARUCO = True
ARUCO_DICT = cv2.aruco.DICT_4X4_50
ARUCO_ID = 0
ARUCO_MARKER_SIZE_M = 0.05
BOX_MARKER_TO_DROP_MM = (0.0, 0.0, 0.0)
DROP_Z_OFFSET_MM = 100.0

# Wide-view search
WIDE_Z_OFFSET_MM = 500.0
WIDE_HOLD_FRAMES = 15
WIDE_PITCH_DEG_OFFSET = 10.0

# Manual box set fallback
ALLOW_MANUAL_BOX_SET = True

# ----------------------------
# Robot motion
# ----------------------------
SPEED = 30
ACC = 200
SLOW_SPEED = 10
SLOW_ACC = 80
WAIT_TIMEOUT = 20

# Dynamic tracking during approach/descend
TRACK_DURING_PICK = True
TRACK_UPDATE_PERIOD_S = 0.15
TRACK_ABORT_LOST_S = 1.0

SEARCH_JOINTS_DEG = [0, -30, 0, 60, 0, 90, 0]

TABLE_Z_MM = -118.0
APPROACH_Z_MM = TABLE_Z_MM + 220.0
HOVER_Z_MM = TABLE_Z_MM + 120.0
GRASP_Z_MM = TABLE_Z_MM + 15.0
LIFT_Z_MM = TABLE_Z_MM + 180.0

# TCP -> gripper-tip offset in TCP frame (mm)
TCP_TO_GRIPPER_MM = (68.6, 0.0, 0.0)
CALIB_XY_BIAS_MM = (0.0, 0.0)

# Safety / calibration
MAX_T_TCP_CAM_TRANSLATION_M = 0.30
REQUIRE_T_TCP_CAM = True
WORK_X_MIN, WORK_X_MAX = 150.0, 800.0
WORK_Y_MIN, WORK_Y_MAX = -600.0, 600.0

# Detection
DEPTH_MIN_M = 0.10
DEPTH_MAX_M = 2.00
DEFAULT_MIN_AREA = 150
STABLE_FRAMES = 5
STABLE_STD_MM = 15.0
TARGET_LOCK_MM = 60.0
VERIFY_DISAPPEAR_MM = 40.0
ALLOW_START_WITH_LOCKED_BOX = True
BOX_RECHECK_DELTA_MM = 30.0
TRACK_MAX_DIST_MM = 80.0
TRACK_MAX_AGE_S = 1.5

# Detector backend
DETECTOR_BACKEND = "yolo"  # "hsv" or "yolo"
YOLO_MODEL_PATH = os.path.join(ROOT, "data", "models", "red_ball.pt")
YOLO_CLASS_NAME = "red_ball"
YOLO_CONF = 0.35

# Gripper (G2)
GRIP_OPEN = 850
GRIP_CLOSE = 0


class State(Enum):
    DETECT_SCENE = 0
    SEARCH_WIDE = 1
    LOCK_BOX = 2
    SELECT_TARGET = 3
    APPROACH = 4
    DESCEND = 5
    GRIP_CLOSE = 6
    LIFT = 7
    RECHECK_BOX = 8
    PLACE = 9
    RETURN = 10


# ----------------------------
# Helpers
# ----------------------------

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_fix():
    if os.path.exists(FIX_PATH):
        try:
            fx = load_json(FIX_PATH)
            for k in ("invert_T", "swap_xy", "negate_x", "negate_y"):
                fx.setdefault(k, False)
            return fx
        except Exception:
            pass
    return {"invert_T": False, "swap_xy": False, "negate_x": False, "negate_y": False}


def load_hsv_params(path):
    cfg = load_json(path)
    p = cfg.get("params", cfg)
    if "min_area" not in p:
        p["min_area"] = DEFAULT_MIN_AREA
    return p


def save_last_arm_ip(ip):
    try:
        os.makedirs(os.path.dirname(ARM_IP_CACHE_PATH), exist_ok=True)
        with open(ARM_IP_CACHE_PATH, "w") as f:
            f.write(ip)
    except Exception:
        pass


def load_last_arm_ip():
    try:
        if os.path.exists(ARM_IP_CACHE_PATH):
            return open(ARM_IP_CACHE_PATH, "r").read().strip()
    except Exception:
        pass
    return ""


def parse_ip_range(spec):
    if "-" not in spec:
        return []
    start, end = spec.split("-", 1)
    start = start.strip()
    end = end.strip()
    sp = start.split(".")
    ep = end.split(".")
    if len(sp) != 4 or len(ep) != 4 or sp[:3] != ep[:3]:
        return []
    try:
        s = int(sp[3]); e = int(ep[3])
    except ValueError:
        return []
    lo, hi = min(s, e), max(s, e)
    return [f"{sp[0]}.{sp[1]}.{sp[2]}.{i}" for i in range(lo, hi + 1)]


def probe_arm_ip(ip):
    try:
        arm = XArmAPI(ip)
        arm.connect()
        code, _st = arm.get_state()
        arm.disconnect()
        return code == 0
    except Exception:
        return False


def resolve_arm_ip():
    env_ip = os.environ.get("ARM_IP", "").strip()
    if env_ip:
        return env_ip
    cached = load_last_arm_ip()
    candidates = []
    if cached:
        candidates.append(cached)
    candidates += [
        "192.168.1.229",
        "192.168.1.201",
        "192.168.1.200",
        "192.168.1.202",
        "192.168.1.203",
    ]
    range_spec = os.environ.get("ARM_IP_RANGE", "").strip()
    if range_spec:
        candidates += parse_ip_range(range_spec)
    seen = set()
    for ip in candidates:
        if ip in seen:
            continue
        seen.add(ip)
        if probe_arm_ip(ip):
            save_last_arm_ip(ip)
            return ip
    return ""


def make_red_mask(bgr, p):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([p["H1_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper1 = np.array([p["H1_max"], p["S_max"], p["V_max"]], dtype=np.uint8)
    lower2 = np.array([p["H2_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper2 = np.array([p["H2_max"], p["S_max"], p["V_max"]], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    k = int(p.get("median_blur", 7))
    if k % 2 == 0:
        k += 1
    if k >= 3:
        mask = cv2.medianBlur(mask, k)
    return mask


def find_red_contours(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < float(min_area):
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        u = int(M["m10"] / M["m00"])
        v = int(M["m01"] / M["m00"])
        out.append((area, u, v, c))
    return out


def robust_depth_from_contour(depth_frame, contour, max_samples=800):
    mask = np.zeros((depth_frame.get_height(), depth_frame.get_width()), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0.0
    if len(xs) > max_samples:
        idx = np.random.choice(len(xs), size=max_samples, replace=False)
        xs = xs[idx]
        ys = ys[idx]
    vals = []
    for u, v in zip(xs, ys):
        d = float(depth_frame.get_distance(int(u), int(v)))
        if DEPTH_MIN_M <= d <= DEPTH_MAX_M:
            vals.append(d)
    return float(np.median(vals)) if vals else 0.0


def deproject(color_frame, u, v, depth_m):
    intr = color_frame.profile.as_video_stream_profile().intrinsics
    Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [u, v], float(depth_m))
    return np.array([Xc, Yc, Zc], dtype=np.float64)


def rpy_deg_to_R(roll, pitch, yaw):
    r = np.deg2rad(roll); p = np.deg2rad(pitch); y = np.deg2rad(yaw)
    Rx = np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r), np.cos(r)]], dtype=np.float64)
    Ry = np.array([[ np.cos(p),0,np.sin(p)],[0,1,0],[-np.sin(p),0,np.cos(p)]], dtype=np.float64)
    Rz = np.array([[np.cos(y),-np.sin(y),0],[np.sin(y), np.cos(y),0],[0,0,1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def T_from_pose_mm_rpy_deg(x, y, z, r, p, w):
    R = rpy_deg_to_R(r, p, w)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array([x, y, z], dtype=np.float64) / 1000.0
    return T


def apply_fix_to_xyz(xyz_m, fix):
    x, y, z = float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2])
    if fix.get("swap_xy", False):
        x, y = y, x
    if fix.get("negate_x", False):
        x = -x
    if fix.get("negate_y", False):
        y = -y
    return np.array([x, y, z], dtype=np.float64)


def cam_to_base(T_base_cam, cam_xyz_m, fix):
    T = np.array(T_base_cam, dtype=np.float64)
    if fix.get("invert_T", False):
        T = np.linalg.inv(T)
    p = np.array([cam_xyz_m[0], cam_xyz_m[1], cam_xyz_m[2], 1.0], dtype=np.float64)
    b = T @ p
    return apply_fix_to_xyz(b[:3], fix)


def compute_T_base_cam(arm, T_tcp_cam, T_base_cam_fixed):
    if T_tcp_cam is None:
        return T_base_cam_fixed, None
    code, pose = arm.get_position(is_radian=False)
    if code != 0 or pose is None:
        return None, None
    x, y, z, r, p, w = pose
    T_base_tcp = T_from_pose_mm_rpy_deg(x, y, z, r, p, w)
    return T_base_tcp @ T_tcp_cam, pose


def sanity_check_T_tcp_cam(T_tcp_cam):
    if T_tcp_cam is None:
        return False, "T_tcp_cam missing"
    t_norm = float(np.linalg.norm(T_tcp_cam[:3, 3]))
    if t_norm > MAX_T_TCP_CAM_TRANSLATION_M:
        return False, f"T_tcp_cam translation too large ({t_norm:.3f} m)"
    det = float(np.linalg.det(T_tcp_cam[:3, :3]))
    if not (0.8 <= det <= 1.2):
        return False, f"T_tcp_cam rotation det out of range ({det:.3f})"
    return True, "ok"


def arm_recover(arm):
    try:
        arm.clean_error()
        arm.clean_warn()
        arm.motion_enable(True)
        arm.set_state(4)
        time.sleep(0.4)
        arm.set_mode(0)
        time.sleep(0.2)
        arm.set_state(0)
        time.sleep(0.6)
    except Exception:
        pass


def arm_ready(arm):
    st = arm.get_state()
    if isinstance(st, tuple):
        state_code = st[0]
    else:
        state_code = st
    if state_code not in (0, 1):
        arm_recover(arm)
    return True


def ik_ok(arm, x_mm, y_mm, z_mm, r_deg, p_deg, y_deg):
    if hasattr(arm, "get_inverse_kinematics"):
        try:
            code, _ = arm.get_inverse_kinematics(
                [float(x_mm), float(y_mm), float(z_mm), float(r_deg), float(p_deg), float(y_deg)],
                is_radian=False
            )
            return code == 0
        except Exception:
            return True
    return True


def move_and_wait(arm, x_mm, y_mm, z_mm, r_deg, p_deg, y_deg, speed, acc):
    if not ik_ok(arm, x_mm, y_mm, z_mm, r_deg, p_deg, y_deg):
        print(f"[IK] fail for ({x_mm:.1f},{y_mm:.1f},{z_mm:.1f})")
        return -1
    arm_ready(arm)
    ret = arm.set_position(
        x=float(x_mm), y=float(y_mm), z=float(z_mm),
        roll=float(r_deg), pitch=float(p_deg), yaw=float(y_deg),
        speed=float(speed), mvacc=float(acc), wait=False,
        timeout=WAIT_TIMEOUT, radius=-1
    )
    if ret != 0:
        print("[MOVE] command failed ret=", ret)
        return ret
    t0 = time.time()
    while True:
        st = arm.get_state()
        if isinstance(st, tuple):
            st = st[0]
        if st == 0:
            break
        if time.time() - t0 > WAIT_TIMEOUT:
            print("[MOVE] timeout")
            return -2
        cv2.waitKey(1)
        time.sleep(0.02)
    return 0


def gripper_open(arm):
    try:
        arm.set_gripper_position(GRIP_OPEN, wait=True, speed=2000)
        return True
    except Exception:
        try:
            arm.open_gripper()
            return True
        except Exception:
            return False


def gripper_close(arm):
    try:
        arm.set_gripper_position(GRIP_CLOSE, wait=True, speed=2000)
        return True
    except Exception:
        try:
            arm.close_gripper()
            return True
        except Exception:
            return False


def apply_tcp_offset_xy(bx_mm, by_mm, rpy_deg):
    R_base_tcp = rpy_deg_to_R(rpy_deg[0], rpy_deg[1], rpy_deg[2])
    tcp_to_grip_m = np.array(TCP_TO_GRIPPER_MM, dtype=np.float64) / 1000.0
    offset_base_mm = (R_base_tcp @ tcp_to_grip_m)[:2] * 1000.0
    return bx_mm - float(offset_base_mm[0]), by_mm - float(offset_base_mm[1])


def apply_xy_bias(bx_mm, by_mm):
    return bx_mm + float(CALIB_XY_BIAS_MM[0]), by_mm + float(CALIB_XY_BIAS_MM[1])


def apply_xy_corrections(bx_mm, by_mm, rpy_deg):
    bx_mm, by_mm = apply_tcp_offset_xy(bx_mm, by_mm, rpy_deg)
    bx_mm, by_mm = apply_xy_bias(bx_mm, by_mm)
    return bx_mm, by_mm


def detect_balls(color_frame, depth_frame, T_base_cam, fix, detector, hsv_p, min_area):
    color = np.asanyarray(color_frame.get_data())
    if detector is None:
        mask = make_red_mask(color, hsv_p)
        contours = find_red_contours(mask, min_area)
        dets = []
        for area, u, v, c in contours:
            dets.append({"uv": (u, v), "contour": c, "area": area})
    else:
        dets = []
        for d in detector.detect(color):
            dets.append({"uv": d.center_uv, "contour": None, "area": 0.0})
        mask = make_red_mask(color, hsv_p)

    balls = []
    for d in dets:
        u, v = d["uv"]
        if d["contour"] is not None:
            depth_m = robust_depth_from_contour(depth_frame, d["contour"])
        else:
            depth_m = float(depth_frame.get_distance(int(u), int(v)))
        if depth_m <= 0 or not (DEPTH_MIN_M <= depth_m <= DEPTH_MAX_M):
            continue
        cam_xyz = deproject(color_frame, u, v, depth_m)
        base_xyz = cam_to_base(T_base_cam, cam_xyz, fix)
        balls.append({
            "uv": (u, v),
            "area": float(d.get("area", 0.0)),
            "cam_xyz": cam_xyz,
            "base_xyz": base_xyz,
        })
    return balls, mask, color


def label_balls(balls, tracker: SimpleXYTracker):
    if not balls:
        return []
    xy_mm = [(b["base_xyz"][0] * 1000.0, b["base_xyz"][1] * 1000.0) for b in balls]
    track_ids = tracker.update(xy_mm)
    labeled = []
    for b, tid in zip(balls, track_ids):
        b = dict(b)
        b["track_id"] = tid
        b["label"] = f"B{tid}"
        labeled.append(b)
    return labeled


def compute_pairwise_distances(labeled):
    out = []
    for i in range(len(labeled)):
        for j in range(i + 1, len(labeled)):
            a = labeled[i]["base_xyz"]
            b = labeled[j]["base_xyz"]
            d = float(np.hypot(a[0] - b[0], a[1] - b[1]))
            out.append((labeled[i]["label"], labeled[j]["label"], d))
    return out


def detect_box_aruco(color_frame):
    if not USE_ARUCO or not hasattr(cv2, "aruco"):
        return None, None
    gray = cv2.cvtColor(np.asanyarray(color_frame.get_data()), cv2.COLOR_BGR2GRAY)
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    else:
        aruco_dict = cv2.aruco.Dictionary_get(ARUCO_DICT)
    if hasattr(cv2.aruco, "ArucoDetector"):
        try:
            params = cv2.aruco.DetectorParameters_create()
        except Exception:
            params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(gray)
    elif hasattr(cv2.aruco, "detectMarkers"):
        try:
            params = cv2.aruco.DetectorParameters_create()
        except Exception:
            params = cv2.aruco.DetectorParameters()
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
    else:
        return None, None
    if ids is None:
        return None, corners
    for i, marker_id in enumerate(ids.flatten()):
        if int(marker_id) == ARUCO_ID:
            return corners[i], corners
    return None, corners


def aruco_to_base(color_frame, T_base_cam, fix, marker_corners):
    intr = color_frame.profile.as_video_stream_profile().intrinsics
    cam_mtx = np.array([[intr.fx, 0, intr.ppx],
                        [0, intr.fy, intr.ppy],
                        [0, 0, 1]], dtype=np.float64)
    dist = np.array(intr.coeffs, dtype=np.float64)
    if hasattr(cv2.aruco, "estimatePoseSingleMarkers"):
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            [marker_corners], ARUCO_MARKER_SIZE_M, cam_mtx, dist
        )
        if rvecs is None or tvecs is None:
            return None
        tvec = tvecs[0].reshape(3)
    else:
        s = ARUCO_MARKER_SIZE_M
        obj = np.array([[-s/2,  s/2, 0],
                        [ s/2,  s/2, 0],
                        [ s/2, -s/2, 0],
                        [-s/2, -s/2, 0]], dtype=np.float64)
        img = np.array(marker_corners, dtype=np.float64).reshape(4, 2)
        ok, _rvec, tvec = cv2.solvePnP(obj, img, cam_mtx, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        tvec = tvec.reshape(3)
    cam_xyz = np.array([tvec[0], tvec[1], tvec[2]], dtype=np.float64)
    base_xyz = cam_to_base(T_base_cam, cam_xyz, fix)
    offset_m = np.array(BOX_MARKER_TO_DROP_MM, dtype=np.float64) / 1000.0
    base_xyz = base_xyz + offset_m
    return base_xyz


def box_from_center(color_frame, depth_frame, T_base_cam, fix):
    u = int(color_frame.get_width() // 2)
    v = int(color_frame.get_height() // 2)
    d = float(depth_frame.get_distance(u, v))
    if not (DEPTH_MIN_M <= d <= DEPTH_MAX_M):
        return None
    cam_xyz = deproject(color_frame, u, v, d)
    return cam_to_base(T_base_cam, cam_xyz, fix)


def stdin_start_requested():
    if not ALLOW_MANUAL_BOX_SET:
        return False
    rlist, _, _ = select.select([sys.stdin], [], [], 0)
    if rlist:
        _ = sys.stdin.readline()
        return True
    return False


def acquire_scene_wide_view(arm):
    code, pose = arm.get_position(is_radian=False)
    if code != 0 or pose is None:
        return False
    x, y, z, r, p, w = pose
    target_z = max(float(z) + WIDE_Z_OFFSET_MM, APPROACH_Z_MM + 100.0)
    target_p = float(p) + WIDE_PITCH_DEG_OFFSET
    print("[WIDE] moving to high view z=", target_z, "pitch=", target_p)
    return move_and_wait(arm, x, y, target_z, r, target_p, w, SPEED, ACC) == 0


def update_box_lock(box_base, box_lock):
    if box_base is None:
        return box_lock
    now = time.time()
    if box_lock["pose"] is None:
        box_lock["pose"] = box_base
        box_lock["ts"] = now
        box_lock["valid"] = True
        return box_lock
    box_lock["pose"] = box_base
    box_lock["ts"] = now
    box_lock["valid"] = True
    return box_lock


def maybe_recheck_box_after_lift(box_base_current, box_lock):
    if box_base_current is None:
        return box_lock, False, None
    if box_lock["pose"] is None:
        return update_box_lock(box_base_current, box_lock), True, 0.0
    dx = (box_base_current[0] - box_lock["pose"][0]) * 1000.0
    dy = (box_base_current[1] - box_lock["pose"][1]) * 1000.0
    delta = float(np.hypot(dx, dy))
    if delta > BOX_RECHECK_DELTA_MM:
        box_lock = update_box_lock(box_base_current, box_lock)
        return box_lock, True, delta
    return box_lock, False, delta


def track_target_xy(pipeline, align, spat, temp, hole, T_base_cam_use, fix, detector, hsv_p, min_area, rpy_deg):
    """Track the closest target for a short period and return last XY in mm."""
    last_xy = None
    t0 = time.time()
    last_seen = time.time()
    while time.time() - t0 < TRACK_ABORT_LOST_S:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue
        depth_frame = spat.process(depth_frame)
        depth_frame = temp.process(depth_frame)
        depth_frame = hole.process(depth_frame).as_depth_frame()

        balls, _mask, _color = detect_balls(
            color_frame, depth_frame, T_base_cam_use, fix, detector, hsv_p, min_area
        )
        if not balls:
            if time.time() - last_seen > TRACK_ABORT_LOST_S:
                break
            continue
        # choose nearest to last_xy if available
        if last_xy is None:
            chosen = balls[0]
        else:
            last = np.array([last_xy[0], last_xy[1]]) / 1000.0
            balls_sorted = sorted(
                balls, key=lambda b: np.linalg.norm(b["base_xyz"][:2] - last)
            )
            chosen = balls_sorted[0]
        bx_mm = chosen["base_xyz"][0] * 1000.0
        by_mm = chosen["base_xyz"][1] * 1000.0
        bx_mm, by_mm = apply_xy_corrections(bx_mm, by_mm, rpy_deg)
        last_xy = (bx_mm, by_mm)
        last_seen = time.time()
        cv2.waitKey(1)
        time.sleep(TRACK_UPDATE_PERIOD_S)
    return last_xy


def main():
    arm_ip = resolve_arm_ip()
    if not arm_ip:
        raise RuntimeError(
            "ARM_IP not set and auto-discovery failed. "
            "Set ARM_IP or ARM_IP_RANGE (e.g. 192.168.1.200-192.168.1.240)."
        )

    hsv_p = load_hsv_params(HSV_PATH)
    min_area = float(hsv_p.get("min_area", DEFAULT_MIN_AREA))
    print("Loaded HSV:", HSV_PATH, "min_area:", min_area)

    T_base_cam = np.load(T_BASE_CAM_PATH)
    print("Loaded T_base_cam:", T_BASE_CAM_PATH)
    T_tcp_cam = None
    if os.path.exists(T_TCP_CAM_PATH):
        T_tcp_cam = np.load(T_TCP_CAM_PATH)
        print("Loaded T_tcp_cam:", T_TCP_CAM_PATH)
    else:
        print("T_tcp_cam not found; using fixed T_base_cam.")

    if REQUIRE_T_TCP_CAM:
        ok, msg = sanity_check_T_tcp_cam(T_tcp_cam)
        if not ok:
            raise RuntimeError(f"Calibration invalid: {msg}. Run solve_tcp_cam_from_ball.py")

    fix = load_fix()
    print("Loaded fix:", fix)

    detector = None
    if DETECTOR_BACKEND == "yolo":
        detector = YOLODetector(YOLO_MODEL_PATH, class_name=YOLO_CLASS_NAME, conf=YOLO_CONF)
        print("Detector: YOLO", YOLO_MODEL_PATH)
    else:
        detector = None
        print("Detector: HSV")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    try:
        pipeline.start(config)
    except RuntimeError as e:
        raise RuntimeError("No RealSense device connected. Plug in D435i and retry.") from e
    align = rs.align(rs.stream.color)
    spat = rs.spatial_filter()
    temp = rs.temporal_filter()
    hole = rs.hole_filling_filter(2)

    arm = XArmAPI(arm_ip)
    arm.connect()

    state = State.DETECT_SCENE
    auto_run = False
    locked_target = None
    target_hist = deque(maxlen=STABLE_FRAMES)
    box_hist = deque(maxlen=STABLE_FRAMES)
    box_base_manual = None
    wide_move_done = False
    wide_frames = 0
    box_lock = {"pose": None, "ts": 0.0, "valid": False}
    tracker = SimpleXYTracker(max_dist_mm=TRACK_MAX_DIST_MM, max_age_s=TRACK_MAX_AGE_S)

    try:
        arm_recover(arm)
        gripper_open(arm)
        arm.set_servo_angle(angle=SEARCH_JOINTS_DEG, is_radian=False,
                            speed=20, mvacc=200, wait=True, timeout=WAIT_TIMEOUT)
        code, pose = arm.get_position(is_radian=False)
        if code != 0:
            raise RuntimeError("get_position failed")
        keep_rpy = (float(pose[3]), float(pose[4]), float(pose[5]))

        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            depth_frame = spat.process(depth_frame)
            depth_frame = temp.process(depth_frame)
            depth_frame = hole.process(depth_frame).as_depth_frame()

            T_base_cam_use, _pose = compute_T_base_cam(arm, T_tcp_cam, T_base_cam)
            if T_base_cam_use is None:
                continue

            balls, mask, color = detect_balls(color_frame, depth_frame, T_base_cam_use, fix, detector, hsv_p, min_area)
            labeled = label_balls(balls, tracker)
            pairwise = compute_pairwise_distances(labeled)

            # Box detection
            box_base = None
            box_corners, _all = detect_box_aruco(color_frame)
            if box_corners is not None:
                box_base = aruco_to_base(color_frame, T_base_cam_use, fix, box_corners)
            elif box_base_manual is not None:
                box_base = box_base_manual

            if box_base is not None:
                box_lock = update_box_lock(box_base, box_lock)

            # Overlay
            for b in labeled:
                u, v = b["uv"]
                cv2.circle(color, (u, v), 10, (0, 255, 0), 2)
                cv2.putText(color, b["label"], (u + 8, v - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            if box_corners is not None:
                cv2.aruco.drawDetectedMarkers(color, [box_corners], np.array([ARUCO_ID]))
                cv2.putText(color, "BOX", (int(box_corners[0][0][0]), int(box_corners[0][0][1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            elif box_lock["pose"] is not None:
                cv2.putText(color, "BOX (locked)", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

            cv2.putText(color, f"state={state.name} auto={auto_run} balls={len(labeled)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(color, "SPACE: start | r: search | b: set box | q: quit",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(color, f"biasXY(mm)={CALIB_XY_BIAS_MM}",
                        (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            if auto_run:
                cv2.putText(color, "AUTO RUNNING", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            if box_lock["pose"] is None:
                cv2.putText(color, "BOX not detected: wide-view required", (10, 155),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            else:
                age = time.time() - box_lock["ts"]
                cv2.putText(color, f"BOX locked age={age:.1f}s", (10, 155),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xFF
            print(f"[INPUT] key={key}")
            if key == ord('q'):
                break
            if key == ord('r'):
                arm_recover(arm)
                arm.set_servo_angle(angle=SEARCH_JOINTS_DEG, is_radian=False,
                                    speed=20, mvacc=200, wait=True, timeout=WAIT_TIMEOUT)
            if key == ord('b') and ALLOW_MANUAL_BOX_SET:
                b = box_from_center(color_frame, depth_frame, T_base_cam_use, fix)
                if b is None:
                    print("[BOX] manual set failed: center depth invalid")
                else:
                    box_base_manual = np.array([b[0], b[1], b[2]], dtype=np.float64)
                    print("[BOX] manual set to", box_base_manual)
            if key == 32:
                auto_run = True
                print("[INPUT] SPACE pressed; starting AUTO sequence")
            if stdin_start_requested():
                auto_run = True
                print("[INPUT] ENTER pressed; starting AUTO sequence")

            if labeled:
                for b in labeled:
                    bx, by, bz = b["base_xyz"]
                    print(f"{b['label']} base XYZ (m): ({bx:.3f}, {by:.3f}, {bz:.3f})")
                for a, b, d in pairwise:
                    print(f"dist {a}-{b}: {d:.3f} m")
            if box_base is not None:
                print(f"BOX base XYZ (m): ({box_base[0]:.3f}, {box_base[1]:.3f}, {box_base[2]:.3f})")

            if not auto_run:
                continue

            balls_ok = len(labeled) > 0
            box_ok = box_lock["pose"] is not None
            if not balls_ok or not box_ok:
                reason = []
                if not balls_ok:
                    reason.append("balls=0")
                if not box_ok:
                    reason.append("box_pose=None")
                print("[FSM] Cannot start:", ", ".join(reason))
                if not box_ok and state != State.SEARCH_WIDE:
                    print("[FSM] DETECT_SCENE -> SEARCH_WIDE because box_pose=None")
                    state = State.SEARCH_WIDE
                    wide_move_done = False
                    wide_frames = 0
                else:
                    state = State.DETECT_SCENE
                continue

            if state == State.SEARCH_WIDE:
                if not wide_move_done:
                    ok = acquire_scene_wide_view(arm)
                    wide_move_done = ok
                    wide_frames = 0
                wide_frames += 1
                if box_lock["pose"] is not None and wide_frames >= WIDE_HOLD_FRAMES:
                    print("[FSM] SEARCH_WIDE -> LOCK_BOX because box locked")
                    state = State.LOCK_BOX
                if box_lock["pose"] is None and wide_frames % 10 == 0:
                    print("Box not detected. Move arm to search pose or press 'b' to set box pose manually.")

            elif state == State.LOCK_BOX:
                if box_lock["pose"] is None:
                    print("[FSM] LOCK_BOX -> SEARCH_WIDE because box_pose=None")
                    state = State.SEARCH_WIDE
                else:
                    print("[FSM] LOCK_BOX -> SELECT_TARGET because box locked")
                    state = State.SELECT_TARGET

            elif state == State.DETECT_SCENE:
                if labeled:
                    target_hist.append([labeled[0]["base_xyz"][0] * 1000.0,
                                        labeled[0]["base_xyz"][1] * 1000.0])
                else:
                    target_hist.clear()
                if box_lock["pose"] is not None:
                    box_hist.append([box_lock["pose"][0] * 1000.0, box_lock["pose"][1] * 1000.0])
                else:
                    box_hist.clear()
                if labeled and box_lock["pose"] is not None and ALLOW_START_WITH_LOCKED_BOX:
                    print("[FSM] DETECT_SCENE -> SELECT_TARGET because locked box + balls present")
                    state = State.SELECT_TARGET
                elif len(target_hist) >= STABLE_FRAMES and len(box_hist) >= STABLE_FRAMES:
                    P = np.vstack(target_hist)
                    B = np.vstack(box_hist)
                    p_std = float(np.linalg.norm(P.std(axis=0)))
                    b_std = float(np.linalg.norm(B.std(axis=0)))
                    print(f"[FSM] stability std: balls={p_std:.1f}mm box={b_std:.1f}mm")
                    if p_std < STABLE_STD_MM and b_std < STABLE_STD_MM:
                        print("[FSM] DETECT_SCENE -> SELECT_TARGET because stable targets+box")
                        state = State.SELECT_TARGET
                    else:
                        print("[FSM] Cannot start: balls_stable=False or box_stable=False")

            elif state == State.SELECT_TARGET:
                labeled_sorted = sorted(labeled, key=lambda b: (b["base_xyz"][1], b["base_xyz"][0]))
                if locked_target is None:
                    locked_target = labeled_sorted[0]
                else:
                    last = np.array(locked_target["base_xyz"][:2])
                    labeled_sorted = sorted(labeled, key=lambda b: np.linalg.norm(b["base_xyz"][:2] - last))
                    locked_target = labeled_sorted[0]
                print(f"[FSM] SELECT_TARGET -> APPROACH because target={locked_target['label']}")
                state = State.APPROACH

            elif state == State.APPROACH:
                bx_mm = locked_target["base_xyz"][0] * 1000.0
                by_mm = locked_target["base_xyz"][1] * 1000.0
                if not (WORK_X_MIN <= bx_mm <= WORK_X_MAX and WORK_Y_MIN <= by_mm <= WORK_Y_MAX):
                    print("[FSM] APPROACH -> DETECT_SCENE because out_of_bounds")
                    state = State.DETECT_SCENE
                    continue
                bx_mm, by_mm = apply_xy_corrections(bx_mm, by_mm, keep_rpy)
                print("[MOVE] approach", bx_mm, by_mm, APPROACH_Z_MM)
                if TRACK_DURING_PICK:
                    tracked = track_target_xy(pipeline, align, spat, temp, hole, T_base_cam_use, fix,
                                              detector, hsv_p, min_area, keep_rpy)
                    if tracked is not None:
                        bx_mm, by_mm = tracked
                if move_and_wait(arm, bx_mm, by_mm, APPROACH_Z_MM, *keep_rpy, SPEED, ACC) != 0:
                    state = State.DETECT_SCENE
                    continue
                print("[FSM] APPROACH -> DESCEND because move ok")
                state = State.DESCEND

            elif state == State.DESCEND:
                bx_mm = locked_target["base_xyz"][0] * 1000.0
                by_mm = locked_target["base_xyz"][1] * 1000.0
                bx_mm, by_mm = apply_xy_corrections(bx_mm, by_mm, keep_rpy)
                print("[MOVE] hover", bx_mm, by_mm, HOVER_Z_MM)
                if TRACK_DURING_PICK:
                    tracked = track_target_xy(pipeline, align, spat, temp, hole, T_base_cam_use, fix,
                                              detector, hsv_p, min_area, keep_rpy)
                    if tracked is not None:
                        bx_mm, by_mm = tracked
                if move_and_wait(arm, bx_mm, by_mm, HOVER_Z_MM, *keep_rpy, SPEED, ACC) != 0:
                    state = State.DETECT_SCENE
                    continue
                print("[MOVE] grasp", bx_mm, by_mm, GRASP_Z_MM)
                if TRACK_DURING_PICK:
                    tracked = track_target_xy(pipeline, align, spat, temp, hole, T_base_cam_use, fix,
                                              detector, hsv_p, min_area, keep_rpy)
                    if tracked is not None:
                        bx_mm, by_mm = tracked
                if move_and_wait(arm, bx_mm, by_mm, GRASP_Z_MM, *keep_rpy, SLOW_SPEED, SLOW_ACC) != 0:
                    state = State.DETECT_SCENE
                    continue
                print("[FSM] DESCEND -> GRIP_CLOSE because reached grasp")
                state = State.GRIP_CLOSE

            elif state == State.GRIP_CLOSE:
                print("[GRIP] closing")
                gripper_close(arm)
                time.sleep(0.3)
                print("[FSM] GRIP_CLOSE -> LIFT because closed")
                state = State.LIFT

            elif state == State.LIFT:
                bx_mm = locked_target["base_xyz"][0] * 1000.0
                by_mm = locked_target["base_xyz"][1] * 1000.0
                bx_mm, by_mm = apply_xy_corrections(bx_mm, by_mm, keep_rpy)
                print("[MOVE] lift", bx_mm, by_mm, LIFT_Z_MM)
                if move_and_wait(arm, bx_mm, by_mm, LIFT_Z_MM, *keep_rpy, SPEED, ACC) != 0:
                    state = State.DETECT_SCENE
                    continue
                print("[FSM] LIFT -> RECHECK_BOX because lifted")
                state = State.RECHECK_BOX

            elif state == State.RECHECK_BOX:
                box_lock, updated, delta = maybe_recheck_box_after_lift(box_base, box_lock)
                if updated:
                    print(f"[BOX] updated after lift delta={delta:.1f} mm")
                else:
                    if delta is None:
                        print("[BOX] using locked pose (box not visible)")
                    else:
                        print(f"[BOX] using locked pose delta={delta:.1f} mm")
                print("[FSM] RECHECK_BOX -> PLACE because recheck done")
                state = State.PLACE

            elif state == State.PLACE:
                if box_lock["pose"] is None:
                    print("[FSM] PLACE -> DETECT_SCENE because box_pose=None")
                    state = State.DETECT_SCENE
                    continue
                drop_x = float(box_lock["pose"][0] * 1000.0)
                drop_y = float(box_lock["pose"][1] * 1000.0)
                drop_x, drop_y = apply_xy_corrections(drop_x, drop_y, keep_rpy)
                drop_z = float(TABLE_Z_MM + DROP_Z_OFFSET_MM)
                print("[MOVE] place", drop_x, drop_y, drop_z)
                if move_and_wait(arm, drop_x, drop_y, APPROACH_Z_MM, *keep_rpy, SPEED, ACC) != 0:
                    state = State.DETECT_SCENE
                    continue
                if move_and_wait(arm, drop_x, drop_y, drop_z, *keep_rpy, SLOW_SPEED, SLOW_ACC) != 0:
                    state = State.DETECT_SCENE
                    continue
                print("[GRIP] opening")
                gripper_open(arm)
                time.sleep(0.3)
                move_and_wait(arm, drop_x, drop_y, APPROACH_Z_MM, *keep_rpy, SPEED, ACC)
                print("[FSM] PLACE -> RETURN because dropped")
                state = State.RETURN

            elif state == State.RETURN:
                arm_recover(arm)
                arm.set_servo_angle(angle=SEARCH_JOINTS_DEG, is_radian=False,
                                    speed=20, mvacc=200, wait=True, timeout=WAIT_TIMEOUT)
                print("[FSM] RETURN -> DETECT_SCENE because search pose")
                locked_target = None
                state = State.DETECT_SCENE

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
