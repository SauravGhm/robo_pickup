#!/usr/bin/env python3
import os, time, json, sys
from collections import deque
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
HSV_PATH = os.path.join(ROOT, "hsv_red.json")
T_BASE_CAM_PATH = os.path.join(ROOT, "data", "calibration", "T_base_cam.npy")
T_TCP_CAM_PATH = os.path.join(ROOT, "data", "calibration", "T_tcp_cam.npy")
FIX_PATH = os.path.join(ROOT, "data", "calibration", "pose_fix.json")

# ----------------------------
# Gripper / robot motion
# ----------------------------
SPEED = 80
ACC = 300
TRACK_SPEED = 60
TRACK_ACC = 100
WAIT_TIMEOUT = 15

# Search pose (edit to your safe "camera sees table" pose)
SEARCH_JOINTS_DEG = [0, -30, 0, 60, 0, 90, 0]
#SEARCH_JOINTS_DEG = [-15.1, 5.9, 25.4, 153.2, 3.5, 142.8, 3.2]


# Table Z (mm) - update from your fingertip test
TABLE_Z_MM = -118.0
APPROACH_Z_MM = TABLE_Z_MM + 220.0
HOVER_Z_MM = TABLE_Z_MM + 120.0
GRASP_Z_MM = TABLE_Z_MM + 15.0
LIFT_Z_MM = TABLE_Z_MM + 180.0

# Box drop pose (mm) - adjust
BOX_X_MM = 500.0
BOX_Y_MM = -350.0
BOX_APPROACH_Z_MM = 220.0
BOX_DROP_Z_MM = 140.0

# TCP -> gripper-tip offset in TCP frame (mm)
TCP_TO_GRIPPER_MM = (-28.3, 0.0, 0.0)

# Safety / calibration
MAX_T_TCP_CAM_TRANSLATION_M = 0.30
REQUIRE_T_TCP_CAM = True
DRY_RUN = False

# Detection / stability
DEPTH_MIN_M = 0.10
DEPTH_MAX_M = 2.00
DEFAULT_MIN_AREA = 150
STABLE_FRAMES = 6
STABLE_STD_MM = 8.0
TRACK_DURATION_S = 1.8
TRACK_PERIOD_S = 0.15

# Multi-pick
AUTO_PICK = True
NO_DET_RESET_S = 3.0

# G2 Gripper
GRIP_OPEN  = 850
GRIP_CLOSE = 0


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

def find_red_candidates(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < float(min_area):
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        u = int(M["m10"] / M["m00"])
        v = int(M["m01"] / M["m00"])
        cands.append((area, u, v, c))
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands

def robust_depth(depth_frame, u, v, win=2):
    d = float(depth_frame.get_distance(int(u), int(v)))
    if DEPTH_MIN_M <= d <= DEPTH_MAX_M:
        return d
    vals = []
    dw = depth_frame.get_width()
    dh = depth_frame.get_height()
    for du in range(-win, win + 1):
        for dv in range(-win, win + 1):
            uu, vv = int(u) + du, int(v) + dv
            if 0 <= uu < dw and 0 <= vv < dh:
                dd = float(depth_frame.get_distance(uu, vv))
                if DEPTH_MIN_M <= dd <= DEPTH_MAX_M:
                    vals.append(dd)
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
    xyz = b[:3]
    return apply_fix_to_xyz(xyz, fix)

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

def arm_stop_ready(arm):
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(True)
    arm.set_state(4)
    time.sleep(0.4)
    arm.set_mode(0)
    time.sleep(0.2)
    arm.set_state(0)
    time.sleep(0.6)

def move_xyz_rpy(arm, x_mm, y_mm, z_mm, r_deg, p_deg, y_deg,
                 speed=SPEED, acc=ACC, wait=True):
    return arm.set_position(
        x=float(x_mm), y=float(y_mm), z=float(z_mm),
        roll=float(r_deg), pitch=float(p_deg), yaw=float(y_deg),
        speed=float(speed), mvacc=float(acc), wait=bool(wait),
        timeout=WAIT_TIMEOUT, radius=-1
    )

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

def choose_target_xy(color_frame, depth_frame, mask, candidates, T_base_cam,
                     fix, last_xy_mm):
    best = None
    for area, u, v, _c in candidates:
        d = robust_depth(depth_frame, u, v, win=2)
        if d <= 0:
            continue
        cam_xyz = deproject(color_frame, u, v, d)
        base_xyz = cam_to_base(T_base_cam, cam_xyz, fix)
        bx_mm = float(base_xyz[0] * 1000.0)
        by_mm = float(base_xyz[1] * 1000.0)
        if last_xy_mm is not None:
            dist = float(np.hypot(bx_mm - last_xy_mm[0], by_mm - last_xy_mm[1]))
        else:
            dist = -area
        best = (dist, bx_mm, by_mm, d, (u, v), area) if best is None or dist < best[0] else best
    if best is None:
        return None
    _, bx_mm, by_mm, d, uv, area = best
    return (bx_mm, by_mm, d, uv, area)

def apply_tcp_offset_xy(bx_mm, by_mm, rpy_deg):
    R_base_tcp = rpy_deg_to_R(rpy_deg[0], rpy_deg[1], rpy_deg[2])
    tcp_to_grip_m = np.array(TCP_TO_GRIPPER_MM, dtype=np.float64) / 1000.0
    offset_base_mm = (R_base_tcp @ tcp_to_grip_m)[:2] * 1000.0
    return bx_mm - float(offset_base_mm[0]), by_mm - float(offset_base_mm[1])

def track_and_move(arm, get_xy_fn, z_mm, rpy_deg):
    last_xy = None
    t0 = time.time()
    while time.time() - t0 < TRACK_DURATION_S:
        xy = get_xy_fn()
        if xy is not None:
            last_xy = xy
            if not DRY_RUN:
                move_xyz_rpy(arm, xy[0], xy[1], z_mm, rpy_deg[0], rpy_deg[1], rpy_deg[2],
                             speed=TRACK_SPEED, acc=TRACK_ACC, wait=False)
        cv2.waitKey(1)
        time.sleep(TRACK_PERIOD_S)
    return last_xy

def poll_aligned_frames(pipeline, align):
    frames = pipeline.poll_for_frames()
    if not frames:
        return None
    frames = align.process(frames)
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()
    if not color_frame or not depth_frame:
        return None
    return color_frame, depth_frame


def main():
    arm_ip = os.environ.get("ARM_IP", "192.168.1.229").strip()
    if not arm_ip:
        raise RuntimeError("ARM_IP not set. Example: export ARM_IP=192.168.1.229")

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
    auto_pick = AUTO_PICK
    print("AUTO_PICK:", auto_pick, "DRY_RUN:", DRY_RUN)

    # RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)
    spat = rs.spatial_filter()
    temp = rs.temporal_filter()
    hole = rs.hole_filling_filter(2)

    # Arm
    arm = XArmAPI(arm_ip)
    arm.connect()
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)
    arm.set_gripper_enable(True)
    arm.set_gripper_mode(0)
    arm.set_gripper_speed(2000)

    try:
        arm_stop_ready(arm)
        gripper_open(arm)

        print("[START] Going SEARCH pose...")
        arm.set_servo_angle(angle=SEARCH_JOINTS_DEG, is_radian=False,
                            speed=20, mvacc=200, wait=True, timeout=WAIT_TIMEOUT)

        code, pose = arm.get_position(is_radian=False)
        if code != 0:
            raise RuntimeError("get_position failed")
        keep_rpy = (float(pose[3]), float(pose[4]), float(pose[5]))
        print("Keeping RPY (deg):", keep_rpy)

        stable_hist = deque(maxlen=STABLE_FRAMES)
        last_xy = None
        last_det_t = time.time()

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

            color = np.asanyarray(color_frame.get_data())
            mask = make_red_mask(color, hsv_p)
            candidates = find_red_candidates(mask, min_area)

            T_base_cam_use, _pose = compute_T_base_cam(arm, T_tcp_cam, T_base_cam)
            target = None
            if T_base_cam_use is not None and candidates:
                target = choose_target_xy(color_frame, depth_frame, mask, candidates, T_base_cam_use, fix, last_xy)

            status = ""
            if target is None:
                stable_hist.clear()
                if (time.time() - last_det_t) > NO_DET_RESET_S:
                    last_xy = None
                status = "NO DETECTION"
            else:
                last_det_t = time.time()
                bx_mm, by_mm, d_m, (u, v), area = target
                bx_mm, by_mm = apply_tcp_offset_xy(bx_mm, by_mm, keep_rpy)
                last_xy = (bx_mm, by_mm)
                stable_hist.append([bx_mm, by_mm])

                cv2.circle(color, (u, v), 10, (0, 255, 0), 2)
                status = f"OK area={area:.0f} d={d_m:.3f}m XY(mm)=({bx_mm:.1f},{by_mm:.1f})"

            cv2.putText(color, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(color, "q: quit | a: toggle auto | space: pick once",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('a'):
                auto_pick = not auto_pick
                print("AUTO_PICK:", auto_pick)
            manual_pick = (key == 32)

            if len(stable_hist) < STABLE_FRAMES:
                continue
            P = np.array(stable_hist, dtype=np.float64)
            std = float(np.linalg.norm(P.std(axis=0)))
            if std > STABLE_STD_MM:
                continue

            target_xy = np.median(P, axis=0)
            if not (auto_pick or manual_pick):
                continue

            # ----------------------------
            # Pick sequence with tracking
            # ----------------------------
            print("\n[PICK] Start target:", (float(target_xy[0]), float(target_xy[1])))
            if DRY_RUN:
                print("[DRY_RUN] Motion disabled; skipping.")
                time.sleep(0.5)
                stable_hist.clear()
                continue

            arm_stop_ready(arm)
            gripper_open(arm)

            # track while approaching
            def get_xy():
                polled = poll_aligned_frames(pipeline, align)
                if polled is None:
                    return None
                cf, df = polled
                df = spat.process(df)
                df = temp.process(df)
                df = hole.process(df).as_depth_frame()
                color2 = np.asanyarray(cf.get_data())
                mask2 = make_red_mask(color2, hsv_p)
                cands2 = find_red_candidates(mask2, min_area)
                T_bc, _pose2 = compute_T_base_cam(arm, T_tcp_cam, T_base_cam)
                if T_bc is None or not cands2:
                    return None
                tgt2 = choose_target_xy(cf, df, mask2, cands2, T_bc, fix, last_xy)
                if tgt2 is None:
                    return None
                bx2, by2, _d2, _uv2, _a2 = tgt2
                bx2, by2 = apply_tcp_offset_xy(bx2, by2, keep_rpy)
                return (bx2, by2)

            last_track_xy = track_and_move(arm, get_xy, APPROACH_Z_MM, keep_rpy)
            if last_track_xy is None:
                print("[PICK] Lost target during approach; abort.")
                continue

            bx, by = last_track_xy
            approach = (bx, by, APPROACH_Z_MM)
            hover = (bx, by, HOVER_Z_MM)
            grasp = (bx, by, GRASP_Z_MM)
            lift = (bx, by, LIFT_Z_MM)

            move_xyz_rpy(arm, *approach, keep_rpy[0], keep_rpy[1], keep_rpy[2], speed=TRACK_SPEED, acc=TRACK_ACC)
            move_xyz_rpy(arm, *hover, keep_rpy[0], keep_rpy[1], keep_rpy[2], speed=TRACK_SPEED, acc=TRACK_ACC)
            move_xyz_rpy(arm, *grasp, keep_rpy[0], keep_rpy[1], keep_rpy[2], speed=10, acc=80)

            print("  [GRIP] closing...")
            gripper_close(arm)
            time.sleep(0.3)

            move_xyz_rpy(arm, *lift, keep_rpy[0], keep_rpy[1], keep_rpy[2], speed=TRACK_SPEED, acc=TRACK_ACC)

            # Place in box
            print("[PLACE] moving to box...")
            move_xyz_rpy(arm, BOX_X_MM, BOX_Y_MM, BOX_APPROACH_Z_MM,
                         keep_rpy[0], keep_rpy[1], keep_rpy[2], speed=SPEED, acc=ACC)
            move_xyz_rpy(arm, BOX_X_MM, BOX_Y_MM, BOX_DROP_Z_MM,
                         keep_rpy[0], keep_rpy[1], keep_rpy[2], speed=10, acc=80)
            gripper_open(arm)
            time.sleep(0.3)
            move_xyz_rpy(arm, BOX_X_MM, BOX_Y_MM, BOX_APPROACH_Z_MM,
                         keep_rpy[0], keep_rpy[1], keep_rpy[2], speed=SPEED, acc=ACC)

            print("[PICK] Done. Looking for next target...\n")
            arm.set_servo_angle(angle=SEARCH_JOINTS_DEG, is_radian=False,
                            speed=20, mvacc=200, wait=True, timeout=WAIT_TIMEOUT)
            stable_hist.clear()
            time.sleep(0.3)

    finally:
        try: pipeline.stop()
        except Exception: pass
        cv2.destroyAllWindows()
        try: arm.disconnect()
        except Exception: pass


if __name__ == "__main__":
    main()
