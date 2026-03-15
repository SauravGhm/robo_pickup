#!/usr/bin/env python3
import os, time, json
import numpy as np
import cv2
import pyrealsense2 as rs
from xarm.wrapper import XArmAPI

# ----------------------------
# Camera
# ----------------------------
W, H, FPS = 640, 480, 30
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HSV_PATH = os.path.join(ROOT, "hsv_red.json")
T_PATH   = os.path.join(ROOT, "data", "calibration", "T_base_cam.npy")
FIX_PATH = os.path.join(ROOT, "data", "calibration", "pose_fix.json")
T_TCP_CAM_PATH = os.path.join(ROOT, "data", "calibration", "T_tcp_cam.npy")

# ---- safety / verification ----
DRY_RUN = False
MAX_T_TCP_CAM_TRANSLATION_M = 0.30
REQUIRE_T_TCP_CAM = True

# ----------------------------
# Robot motion (safe)
# ----------------------------
SPEED = 30
ACC   = 200
WAIT_TIMEOUT = 15

# Search pose (edit to your safe "camera sees table" pose)
SEARCH_JOINTS_DEG = [0, -30, 0, 60, 0, 90, 0]

# ----------------------------
# Table Z (you measured fingertip contact)
# You said: "Moved to Z = -117.82 mm | ret=0" when fingertips touched paper
# Put your best value here (and tune if needed).
# ----------------------------
TABLE_Z_MM = -118.0

# Heights relative to table
APPROACH_Z_MM = TABLE_Z_MM + 220.0
HOVER_Z_MM    = TABLE_Z_MM + 140.0
GRASP_Z_MM    = TABLE_Z_MM + 10.0     # close to table; tune +/- 5-10 mm
LIFT_Z_MM     = TABLE_Z_MM + 180.0

# Workspace bounds sanity (mm)
BASE_X_MIN, BASE_X_MAX = -1000.0, 1000.0
BASE_Y_MIN, BASE_Y_MAX = -1000.0, 1000.0


# Depth robustness (D435i)
MAX_SAMPLES_FROM_MASK = 2000
DEPTH_MIN_M = 0.12
DEPTH_MAX_M = 2.00

# HSV min area fallback
DEFAULT_MIN_AREA = 150.0

# G2 Gripper
GRIP_OPEN  = 850
GRIP_CLOSE = 0

# TCP -> gripper-tip offset in TCP frame (mm). Adjust for your mount.
TCP_TO_GRIPPER_MM = (-25.4, 0.0, 0.0)

# ----------------------------
# Transform correction modes
# ----------------------------
# We will compute base point as:
#   p_base = (maybe_invert_T ? inv(T) : T) @ [p_cam,1]
# then apply optional swap/negate:
#   [x,y,z] = [sx*x, sy*y, z] and maybe swap x<->y
#
# If your robot goes left when ball is right, the fix is often:
#   - invert_T = True   OR
#   - negate_x or negate_y (depending on your base axes)
#
DEFAULT_FIX = {
    "invert_T": False,
    "swap_xy": False,
    "negate_x": False,
    "negate_y": False
}

# ----------------------------
# Helpers
# ----------------------------
def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"[SAVED] {path} = {obj}")

def load_fix():
    if os.path.exists(FIX_PATH):
        try:
            fx = load_json(FIX_PATH)
            for k,v in DEFAULT_FIX.items():
                if k not in fx:
                    fx[k] = v
            return fx
        except Exception:
            pass
    return dict(DEFAULT_FIX)

def load_hsv(path):
    cfg = load_json(path)
    return cfg["params"]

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

def contour_center_and_area(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < float(min_area):
        return None, area
    M = cv2.moments(c)
    if M["m00"] == 0:
        return None, area
    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])
    return (u, v), area

def robust_depth_from_mask(depth_frame, mask, max_samples=2000):
    """
    Samples pixels from mask, scales into depth frame coords.
    Returns median depth (m).
    """
    depth_frame = depth_frame.as_depth_frame()
    if not depth_frame:
        return 0.0

    depth_w = depth_frame.get_width()
    depth_h = depth_frame.get_height()
    mask_h, mask_w = mask.shape[:2]
    if mask_w == 0 or mask_h == 0:
        return 0.0

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0.0

    n = len(xs)
    if n > max_samples:
        idx = np.random.choice(n, size=max_samples, replace=False)
        xs = xs[idx]
        ys = ys[idx]

    sx = depth_w / float(mask_w)
    sy = depth_h / float(mask_h)

    vals = []
    for u, v in zip(xs, ys):
        ud = int(u * sx)
        vd = int(v * sy)

        if ud < 0: ud = 0
        if vd < 0: vd = 0
        if ud >= depth_w: ud = depth_w - 1
        if vd >= depth_h: vd = depth_h - 1

        d = float(depth_frame.get_distance(ud, vd))
        if DEPTH_MIN_M <= d <= DEPTH_MAX_M:
            vals.append(d)

    if not vals:
        return 0.0
    return float(np.median(vals))

def deproject(color_frame, u, v, d_m):
    intr = color_frame.profile.as_video_stream_profile().intrinsics
    Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], float(d_m))
    return np.array([Xc, Yc, Zc], dtype=np.float64)  # meters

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
    xyz = apply_fix_to_xyz(xyz, fix)
    return xyz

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

def rpy_deg_to_R(roll, pitch, yaw):
    r = np.deg2rad(roll)
    p = np.deg2rad(pitch)
    y = np.deg2rad(yaw)

    Rx = np.array([[1,0,0],
                   [0,np.cos(r),-np.sin(r)],
                   [0,np.sin(r), np.cos(r)]], dtype=np.float64)
    Ry = np.array([[ np.cos(p),0,np.sin(p)],
                   [0,1,0],
                   [-np.sin(p),0,np.cos(p)]], dtype=np.float64)
    Rz = np.array([[np.cos(y),-np.sin(y),0],
                   [np.sin(y), np.cos(y),0],
                   [0,0,1]], dtype=np.float64)
    return Rz @ Ry @ Rx

def T_from_pose_mm_rpy_deg(x, y, z, r, p, w):
    R = rpy_deg_to_R(r, p, w)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array([x, y, z], dtype=np.float64) / 1000.0
    return T

def compute_T_base_cam(arm, T_tcp_cam, T_base_cam_fixed):
    if T_tcp_cam is None:
        return T_base_cam_fixed
    code, pose = arm.get_position(is_radian=False)
    if code != 0 or pose is None:
        return None
    x, y, z, r, p, w = pose
    T_base_tcp = T_from_pose_mm_rpy_deg(x, y, z, r, p, w)
    return T_base_tcp @ T_tcp_cam

def within_bounds_xy_mm(x_mm, y_mm):
    return (BASE_X_MIN <= x_mm <= BASE_X_MAX) and (BASE_Y_MIN <= y_mm <= BASE_Y_MAX)

def arm_stop_ready(arm):
    # Robust recovery for code 21/23 type situations
    try:
        arm.clean_error()
        arm.clean_warn()
    except Exception:
        pass
    try:
        arm.motion_enable(True)
    except Exception:
        pass
    try:
        arm.set_mode(0)
        time.sleep(0.1)
    except Exception:
        pass
    try:
        arm.set_state(4)   # stop
        time.sleep(0.5)
    except Exception:
        pass
    try:
        arm.set_state(0)   # ready
        time.sleep(0.8)
    except Exception:
        pass

def go_search_pose(arm):
    return arm.set_servo_angle(angle=SEARCH_JOINTS_DEG, is_radian=False,
                               speed=SPEED, mvacc=ACC, wait=True, timeout=WAIT_TIMEOUT)

def get_rpy_deg(arm):
    code, pose = arm.get_position(is_radian=False)
    if code != 0 or pose is None:
        raise RuntimeError(f"get_position failed code={code}, pose={pose}")
    # pose: [x,y,z,roll,pitch,yaw] (mm, deg)
    return float(pose[3]), float(pose[4]), float(pose[5])

def move_xyz_rpy(arm, x_mm, y_mm, z_mm, r_deg, p_deg, y_deg, speed=SPEED, acc=ACC):
    return arm.set_position(
        x=float(x_mm), y=float(y_mm), z=float(z_mm),
        roll=float(r_deg), pitch=float(p_deg), yaw=float(y_deg),
        speed=float(speed), mvacc=float(acc), wait=True, timeout=WAIT_TIMEOUT, radius=-1
    )

def gripper_init(arm):
    try:
        arm.set_gripper_enable(True)
        time.sleep(0.2)
        arm.set_gripper_mode(0)
        time.sleep(0.2)
    except Exception:
        pass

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

# ----------------------------
# Main
# ----------------------------
def main():
    arm_ip = os.environ.get("ARM_IP", "").strip()
    if not arm_ip:
        raise RuntimeError("ARM_IP not set. Example: export ARM_IP=192.168.1.229")

    hsv_p = load_hsv(HSV_PATH)
    min_area = float(hsv_p.get("min_area", DEFAULT_MIN_AREA))
    print("Loaded HSV:", HSV_PATH)
    print("min_area:", min_area)

    T_base_cam = np.load(T_PATH)
    print("Loaded T_base_cam:", T_PATH)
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
    print("Controls:")
    print("  SPACE -> pick once")
    print("  r     -> go SEARCH")
    print("  o/c   -> open/close gripper")
    print("  i     -> toggle invert_T")
    print("  x     -> toggle negate_x")
    print("  y     -> toggle negate_y")
    print("  t     -> toggle swap_xy")
    print("  s     -> save fix to data/calibration/pose_fix.json")
    print("  q     -> quit\n")

    # RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    # depth filters
    dec = rs.decimation_filter(2)
    spat = rs.spatial_filter()
    temp = rs.temporal_filter()
    hole = rs.hole_filling_filter(1)

    # Arm
    arm = XArmAPI(arm_ip)
    arm.connect()

    try:
        arm_stop_ready(arm)
        gripper_init(arm)
        gripper_open(arm)

        print("[START] Going SEARCH pose...")
        ret = go_search_pose(arm)
        print("SEARCH ret:", ret, "state:", arm.get_state(), "err/warn:", arm.get_err_warn_code())

        r_deg, p_deg, y_deg = get_rpy_deg(arm)
        print("Keeping RPY (deg):", (r_deg, p_deg, y_deg))

        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # filter depth
            df = depth_frame
            df = dec.process(df)
            df = spat.process(df)
            df = temp.process(df)
            df = hole.process(df)
            depth_f = df.as_depth_frame()

            color = np.asanyarray(color_frame.get_data())
            mask = make_red_mask(color, hsv_p)
            center, area = contour_center_and_area(mask, min_area=min_area)

            status = ""
            ball_xy_mm = None
            d_m = 0.0

            if center is None:
                status = f"NO DETECTION area={area:.0f} (min={min_area:.0f}) | fix={fix}"
            else:
                u, v = center
                d_m = robust_depth_from_mask(depth_f, mask, max_samples=MAX_SAMPLES_FROM_MASK)
                if d_m <= 0:
                    status = f"DEPTH INVALID (too close/occlusion) | fix={fix}"
                else:
                    cam_xyz = deproject(color_frame, u, v, d_m)     # meters
                    T_base_cam_use = compute_T_base_cam(arm, T_tcp_cam, T_base_cam)
                    if T_base_cam_use is None:
                        status = f"ARM POSE INVALID | fix={fix}"
                    else:
                        base_xyz = cam_to_base(T_base_cam_use, cam_xyz, fix) # meters
                        bx_mm = float(base_xyz[0] * 1000.0)
                        by_mm = float(base_xyz[1] * 1000.0)

                        if within_bounds_xy_mm(bx_mm, by_mm):
                            ball_xy_mm = (bx_mm, by_mm)
                            status = f"OK area={area:.0f} d={d_m:.3f}m XY(mm)=({bx_mm:.1f},{by_mm:.1f}) tableZ={TABLE_Z_MM:.1f} | fix={fix}"
                        else:
                            status = f"REJECT XY(mm)=({bx_mm:.1f},{by_mm:.1f}) out of bounds | fix={fix}"

                cv2.circle(color, (u, v), 10, (0, 255, 0), 2)

            cv2.putText(color, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
            cv2.putText(color, "SPACE: pick | r: search | o/c: grip | i/x/y/t: fix | s: save | q: quit",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255,255,255), 2)
            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            if key == ord('i'):
                fix["invert_T"] = not fix["invert_T"]
                print("[FIX] invert_T ->", fix["invert_T"])
                continue
            if key == ord('x'):
                fix["negate_x"] = not fix["negate_x"]
                print("[FIX] negate_x ->", fix["negate_x"])
                continue
            if key == ord('y'):
                fix["negate_y"] = not fix["negate_y"]
                print("[FIX] negate_y ->", fix["negate_y"])
                continue
            if key == ord('t'):
                fix["swap_xy"] = not fix["swap_xy"]
                print("[FIX] swap_xy ->", fix["swap_xy"])
                continue
            if key == ord('s'):
                save_json(FIX_PATH, fix)
                continue

            if key == ord('r'):
                print("\n[RESET] SEARCH pose")
                arm_stop_ready(arm)
                go_search_pose(arm)
                continue

            if key == ord('o'):
                print("\n[GRIPPER] open")
                gripper_open(arm)
                continue

            if key == ord('c'):
                print("\n[GRIPPER] close")
                gripper_close(arm)
                continue

            if key != 32:  # SPACE
                continue

            # ----------------------------
            # PICK ONCE
            # ----------------------------
            if ball_xy_mm is None:
                print("\n[PICK] No valid XY; adjust fix using i/x/y/t until it matches your table layout.")
                continue

            bx, by = ball_xy_mm
            R_base_tcp = rpy_deg_to_R(r_deg, p_deg, y_deg)
            tcp_to_grip_m = np.array(TCP_TO_GRIPPER_MM, dtype=np.float64) / 1000.0
            offset_base_mm = (R_base_tcp @ tcp_to_grip_m)[:2] * 1000.0
            bx -= float(offset_base_mm[0])
            by -= float(offset_base_mm[1])
            approach = (bx, by, APPROACH_Z_MM)
            hover    = (bx, by, HOVER_Z_MM)
            grasp    = (bx, by, GRASP_Z_MM)
            lift     = (bx, by, LIFT_Z_MM)

            print("\n[PICK] XY(mm):", (bx, by), "depth(m):", d_m)
            print("  Approach:", approach)
            print("  Hover:   ", hover)
            print("  Grasp:   ", grasp)
            print("  Lift:    ", lift)
            print("  Using fix:", fix)
            print("  TCP->grip offset (mm):", TCP_TO_GRIPPER_MM)

            if DRY_RUN:
                print("[DRY_RUN] Motion disabled; verify XY direction visually before moving.")
                continue

            # Recover state
            arm_stop_ready(arm)

            # Open
            gripper_open(arm)
            time.sleep(0.2)

            # Move sequence
            ret1 = move_xyz_rpy(arm, *approach, r_deg, p_deg, y_deg)
            print("  approach ret:", ret1)
            if ret1 != 0:
                print("  Approach failed. Try fixing transform (i/x/y/t).")
                continue

            ret2 = move_xyz_rpy(arm, *hover, r_deg, p_deg, y_deg)
            print("  hover ret:", ret2)
            if ret2 != 0:
                print("  Hover failed.")
                continue

            # Slow descend
            ret3 = move_xyz_rpy(arm, *grasp, r_deg, p_deg, y_deg, speed=10, acc=80)
            print("  grasp ret:", ret3)
            if ret3 != 0:
                print("  Grasp descend failed. Increase GRASP_Z_MM (higher) for safety.")
                continue

            # Close gripper at grasp
            print("  [GRIP] closing...")
            gripper_close(arm)
            time.sleep(0.4)

            # Lift
            ret4 = move_xyz_rpy(arm, *lift, r_deg, p_deg, y_deg)
            print("  lift ret:", ret4)

            # Back to hover/approach optional
            move_xyz_rpy(arm, *approach, r_deg, p_deg, y_deg)

            print("[PICK] Done. If it closes early/late, tune GRASP_Z_MM and TABLE_Z_MM.\n")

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
