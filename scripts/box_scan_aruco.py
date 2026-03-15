#!/usr/bin/env python3
import os
import sys
import time
import json

import numpy as np
import cv2
import pyrealsense2 as rs
from xarm.wrapper import XArmAPI

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

# ----------------------------
# Camera + calibration
# ----------------------------
W, H, FPS = 640, 480, 30
T_BASE_CAM_PATH = os.path.join(ROOT, "data", "calibration", "T_base_cam.npy")
T_TCP_CAM_PATH = os.path.join(ROOT, "data", "calibration", "T_tcp_cam.npy")
FIX_PATH = os.path.join(ROOT, "data", "calibration", "pose_fix.json")
OUT_PATH = os.path.join(ROOT, "data", "calibration", "box_pose.npy")

# ----------------------------
# ArUco box marker
# ----------------------------
ARUCO_DICT = cv2.aruco.DICT_4X4_50
ARUCO_ID = 0
ARUCO_MARKER_SIZE_M = 0.05

# ----------------------------
# Scan parameters
# ----------------------------
Z_START_OFFSET_MM = 50.0
Z_END_OFFSET_MM = 350.0
Z_STEP_MM = 60.0
SETTLE_S = 0.6
WAIT_TIMEOUT = 20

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

def detect_box_aruco(color_frame):
    if not hasattr(cv2, "aruco"):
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
    else:
        try:
            params = cv2.aruco.DetectorParameters_create()
        except Exception:
            params = cv2.aruco.DetectorParameters()
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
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
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
        [marker_corners], ARUCO_MARKER_SIZE_M, cam_mtx, dist
    )
    if rvecs is None or tvecs is None:
        return None
    tvec = tvecs[0].reshape(3)
    cam_xyz = np.array([tvec[0], tvec[1], tvec[2]], dtype=np.float64)
    return cam_to_base(T_base_cam, cam_xyz, fix)

def move_and_wait(arm, x_mm, y_mm, z_mm, r_deg, p_deg, y_deg, speed=20, acc=200):
    ret = arm.set_position(x=float(x_mm), y=float(y_mm), z=float(z_mm),
                           roll=float(r_deg), pitch=float(p_deg), yaw=float(y_deg),
                           speed=float(speed), mvacc=float(acc),
                           wait=False, timeout=WAIT_TIMEOUT, radius=-1)
    if ret != 0:
        return ret
    t0 = time.time()
    while True:
        st = arm.get_state()
        if isinstance(st, tuple):
            st = st[0]
        if st == 0:
            break
        if time.time() - t0 > WAIT_TIMEOUT:
            return -2
        cv2.waitKey(1)
        time.sleep(0.02)
    return 0


def main():
    arm_ip = os.environ.get("ARM_IP", "").strip()
    if not arm_ip:
        raise RuntimeError("ARM_IP not set. Example: export ARM_IP=192.168.1.229")

    T_base_cam = np.load(T_BASE_CAM_PATH)
    T_tcp_cam = np.load(T_TCP_CAM_PATH) if os.path.exists(T_TCP_CAM_PATH) else None
    fix = load_fix()

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    arm = XArmAPI(arm_ip)
    arm.connect()
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)

    code, pose = arm.get_position(is_radian=False)
    if code != 0:
        raise RuntimeError("get_position failed")
    x, y, z, r, p, w = pose

    try:
        found = False
        for dz in np.arange(Z_START_OFFSET_MM, Z_END_OFFSET_MM + 1e-6, Z_STEP_MM):
            target_z = z + float(dz)
            print("[SCAN] move to z=", target_z)
            if move_and_wait(arm, x, y, target_z, r, p, w) != 0:
                continue
            time.sleep(SETTLE_S)

            # capture a few frames at this height
            for _ in range(10):
                frames = pipeline.wait_for_frames()
                frames = align.process(frames)
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                T_base_cam_use, _pose = compute_T_base_cam(arm, T_tcp_cam, T_base_cam)
                if T_base_cam_use is None:
                    continue
                box_corners, _all = detect_box_aruco(color_frame)
                if box_corners is not None:
                    box_base = aruco_to_base(color_frame, T_base_cam_use, fix, box_corners)
                    if box_base is not None:
                        np.save(OUT_PATH, box_base)
                        print("[FOUND] box base XYZ (m):", box_base)
                        print("[SAVED]", OUT_PATH)
                        found = True
                        break
                cv2.waitKey(1)
            if found:
                break

        if not found:
            print("[FAIL] No ArUco box detected. Raise Z more or attach marker.")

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
