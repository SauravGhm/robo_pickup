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
T_TCP_CAM_PATH = os.path.join(ROOT, "data", "calibration", "T_tcp_cam.npy")

# ---- safety / verification ----
DRY_RUN = False
MAX_T_TCP_CAM_TRANSLATION_M = 0.30
REQUIRE_T_TCP_CAM = True

# ----------------------------
# Robot motion
# ----------------------------
SPEED = 30
ACC   = 200
WAIT_TIMEOUT = 15

# Safe "search" pose where camera sees workspace (edit if needed)
SEARCH_JOINTS_DEG = [0, -30, 0, 60, 0, 90, 0]

# ----------------------------
# IMPORTANT: Table Z from your paper test
# ----------------------------
TABLE_Z_MM = -132  # <<<<<<< SET THIS VALUE PROPERLY

# Pick heights relative to table (tune later)
APPROACH_Z_MM = TABLE_Z_MM + 200.0
HOVER_Z_MM    = TABLE_Z_MM + 120.0
GRASP_Z_MM    = TABLE_Z_MM + 25.0    # <<< this is the key fix
LIFT_Z_MM     = TABLE_Z_MM + 160.0

# Workspace bounds for XY sanity (mm)
BASE_X_MIN, BASE_X_MAX = 150.0, 650.0
BASE_Y_MIN, BASE_Y_MAX = -350.0, 350.0

# Depth robustness
MAX_SAMPLES_FROM_MASK = 2000
DEPTH_MIN_M = 0.12
DEPTH_MAX_M = 2.00

# Gripper (G2)
GRIP_OPEN  = 850
GRIP_CLOSE = 0

# TCP -> gripper-tip offset in TCP frame (mm). Adjust for your mount.
TCP_TO_GRIPPER_MM = (0.0, 0.0, 0.0)

# ----------------------------
# Helpers
# ----------------------------
def load_hsv(path):
    with open(path, "r") as f:
        return json.load(f)

def make_red_mask(bgr, p):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([p["H1_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper1 = np.array([p["H1_max"], p["S_max"], p["V_max"]], dtype=np.uint8)
    lower2 = np.array([p["H2_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper2 = np.array([p["H2_max"], p["S_max"], p["V_max"]], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    k = int(p.get("median_blur", 7))
    if k % 2 == 0: k += 1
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

    vals = []
    sx = depth_w / float(mask_w)
    sy = depth_h / float(mask_h)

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

    return float(np.median(vals)) if vals else 0.0

def deproject(color_frame, u, v, depth_m):
    intr = color_frame.profile.as_video_stream_profile().intrinsics
    Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [u, v], depth_m)
    return np.array([Xc, Yc, Zc], dtype=np.float64)

def cam_to_base(T_base_cam, cam_xyz_m):
    p = np.array([cam_xyz_m[0], cam_xyz_m[1], cam_xyz_m[2], 1.0], dtype=np.float64)
    b = T_base_cam @ p
    return b[:3]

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

def within_bounds_xy(ball_base_mm):
    x, y = float(ball_base_mm[0]), float(ball_base_mm[1])
    return (BASE_X_MIN <= x <= BASE_X_MAX) and (BASE_Y_MIN <= y <= BASE_Y_MAX)

def arm_stop_ready(arm):
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(True)
    arm.set_state(4)    # STOP
    time.sleep(0.4)
    arm.set_mode(0)
    time.sleep(0.2)
    arm.set_state(0)    # READY
    time.sleep(0.6)

def go_search_pose(arm):
    return arm.set_servo_angle(angle=SEARCH_JOINTS_DEG, is_radian=False,
                               speed=20, mvacc=200, wait=True, timeout=WAIT_TIMEOUT)

def get_rpy_deg(arm):
    code, pose = arm.get_position(is_radian=False)
    if code != 0:
        return (180.0, 0.0, 0.0)
    return (float(pose[3]), float(pose[4]), float(pose[5]))

def move_xyz_rpy(arm, x_mm, y_mm, z_mm, r_deg, p_deg, y_deg, speed=SPEED, acc=ACC):
    return arm.set_position(x=float(x_mm), y=float(y_mm), z=float(z_mm),
                            roll=float(r_deg), pitch=float(p_deg), yaw=float(y_deg),
                            speed=float(speed), mvacc=float(acc),
                            wait=True, timeout=WAIT_TIMEOUT, radius=-1)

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

    hsv_cfg = load_hsv(HSV_PATH)
    hsv_p = hsv_cfg["params"]
    min_area = float(hsv_p.get("min_area", 150.0))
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

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    dec = rs.decimation_filter(2)
    spat = rs.spatial_filter()
    temp = rs.temporal_filter()
    hole = rs.hole_filling_filter(1)

    arm = XArmAPI(arm_ip)
    arm.connect()

    try:
        arm_stop_ready(arm)
        gripper_init(arm)
        gripper_open(arm)

        print("\n[START] Moving to SEARCH pose...")
        go_search_pose(arm)

        r_deg, p_deg, y_deg = get_rpy_deg(arm)
        print("Keeping RPY (deg):", (r_deg, p_deg, y_deg))

        print("\nControls:")
        print("  SPACE  -> pick once")
        print("  r      -> return to SEARCH pose")
        print("  o/c    -> open/close gripper")
        print("  q      -> quit\n")

        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            df = depth_frame
            df = dec.process(df)
            df = spat.process(df)
            df = temp.process(df)
            df = hole.process(df)
            depth_frame_f = df.as_depth_frame()

            color = np.asanyarray(color_frame.get_data())
            mask = make_red_mask(color, hsv_p)
            center, area = contour_center_and_area(mask, min_area=min_area)

            ball_base_mm = None
            if center is None:
                status = f"NO DETECTION area={area:.0f} (min={min_area:.0f})"
            else:
                u, v = center
                d = robust_depth_from_mask(depth_frame_f, mask, max_samples=MAX_SAMPLES_FROM_MASK)
                if d <= 0:
                    status = "DEPTH INVALID (too close/occlusion)."
                else:
                    cam_xyz = deproject(color_frame, u, v, d)
                    T_base_cam_use = compute_T_base_cam(arm, T_tcp_cam, T_base_cam)
                    if T_base_cam_use is None:
                        status = "ARM POSE INVALID."
                    else:
                        base_xyz = cam_to_base(T_base_cam_use, cam_xyz)
                        ball_base_mm = base_xyz * 1000.0

                        # IMPORTANT: Use only X,Y; ignore Z from vision for now
                        if not within_bounds_xy(ball_base_mm):
                            status = f"REJECT XY (mm)=({ball_base_mm[0]:.1f},{ball_base_mm[1]:.1f})"
                            ball_base_mm = None
                        else:
                            status = f"OK area={area:.0f} XY(mm)=({ball_base_mm[0]:.1f},{ball_base_mm[1]:.1f})  tableZ={TABLE_Z_MM:.1f}"
                cv2.circle(color, (u, v), 10, (0,255,0), 2)

            cv2.putText(color, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(color, f"SPACE: pick | r: search | o/c: grip | q: quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                arm_stop_ready(arm)
                go_search_pose(arm)
                continue
            if key == ord('o'):
                gripper_open(arm); continue
            if key == ord('c'):
                gripper_close(arm); continue

            if key != 32:
                continue

            if ball_base_mm is None:
                print("\n[PICK] No valid ball XY; skipping.")
                continue

            bx, by = float(ball_base_mm[0]), float(ball_base_mm[1])
            R_base_tcp = rpy_deg_to_R(r_deg, p_deg, y_deg)
            tcp_to_grip_m = np.array(TCP_TO_GRIPPER_MM, dtype=np.float64) / 1000.0
            offset_base_mm = (R_base_tcp @ tcp_to_grip_m)[:2] * 1000.0
            bx -= float(offset_base_mm[0])
            by -= float(offset_base_mm[1])

            approach = (bx, by, APPROACH_Z_MM)
            hover    = (bx, by, HOVER_Z_MM)
            grasp    = (bx, by, GRASP_Z_MM)
            lift     = (bx, by, LIFT_Z_MM)

            print("\n[PICK] Using XY:", (bx, by))
            print("  approach:", approach)
            print("  hover:   ", hover)
            print("  grasp:   ", grasp, "  (TABLE_Z_MM =", TABLE_Z_MM, ")")
            print("  TCP->grip offset (mm):", TCP_TO_GRIPPER_MM)

            if DRY_RUN:
                print("[DRY_RUN] Motion disabled; verify XY direction visually before moving.")
                continue

            arm_stop_ready(arm)
            gripper_open(arm)

            ret1 = move_xyz_rpy(arm, *approach, r_deg, p_deg, y_deg)
            print("  approach ret:", ret1)
            if ret1 != 0: continue

            ret2 = move_xyz_rpy(arm, *hover, r_deg, p_deg, y_deg)
            print("  hover ret:   ", ret2)
            if ret2 != 0: continue

            ret3 = move_xyz_rpy(arm, *grasp, r_deg, p_deg, y_deg, speed=8, acc=80)
            print("  grasp ret:   ", ret3)
            if ret3 != 0: continue

            print("  [GRIP] closing...")
            gripper_close(arm)
            time.sleep(0.4)

            ret4 = move_xyz_rpy(arm, *lift, r_deg, p_deg, y_deg, speed=15, acc=120)
            print("  lift ret:    ", ret4)

            print("[PICK] Done.\n")

    finally:
        try: pipeline.stop()
        except Exception: pass
        cv2.destroyAllWindows()
        try: arm.disconnect()
        except Exception: pass

if __name__ == "__main__":
    main()
