#!/usr/bin/env python3
import os, json, time, sys
import numpy as np
import cv2
import pyrealsense2 as rs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from xarm.wrapper import XArmAPI
from robot.pose_library import POSES_DEG

W, H, FPS = 640, 480, 30

HSV_PATH = os.path.join(ROOT, "hsv_red.json")
OUT_PATH = os.path.join(ROOT, "data", "calibration", "T_tcp_cam.npy")

# ---- detection / depth ----
DEPTH_MIN_M = 0.08
DEPTH_MAX_M = 2.00
MIN_AREA_DEFAULT = 500
MAX_SAMPLES_FROM_MASK = 800

# ---- sampling ----
N_SAMPLES = 20
SETTLE_S = 0.6
AUTO_MODE = True
AUTO_STABLE_WINDOW = 12
AUTO_STD_MAX_M = 0.006
AUTO_DETECT_TIMEOUT_S = 8.0
AUTO_MAX_PASSES = 3

# ---- solve sanity ----
OUTLIER_MAD_SCALE = 3.5
OUTLIER_MIN_THRESH_M = 0.02
MAX_OUTLIER_ITERS = 5
MIN_INLIERS = 8
MAX_TRANSLATION_M = 0.30
MAX_RMSE_M = 0.03
FORCE_SAVE = False

# ------------------------
# math helpers
# ------------------------
def rpy_deg_to_R(roll, pitch, yaw):
    # xArm uses roll-pitch-yaw (deg). We'll assume intrinsic XYZ (roll around X, pitch around Y, yaw around Z).
    # This is standard in many robotics libs; if your axes are off, this is still a good starting point.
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
    T[:3,:3] = R
    T[:3, 3] = np.array([x, y, z], dtype=np.float64) / 1000.0
    return T

def se3_from_vec(xi):
    # xi = [tx, ty, tz, rx, ry, rz] where r* is axis-angle (rad)
    t = np.array(xi[:3], dtype=np.float64)
    w = np.array(xi[3:], dtype=np.float64)
    th = np.linalg.norm(w)
    if th < 1e-12:
        R = np.eye(3)
    else:
        k = w / th
        K = np.array([[0, -k[2], k[1]],
                      [k[2], 0, -k[0]],
                      [-k[1], k[0], 0]], dtype=np.float64)
        R = np.eye(3) + np.sin(th)*K + (1-np.cos(th))*(K@K)
    T = np.eye(4, dtype=np.float64)
    T[:3,:3] = R
    T[:3,3] = t
    return T

# ------------------------
# vision helpers
# ------------------------
def load_hsv_params(path):
    with open(path, "r") as f:
        cfg = json.load(f)
    return cfg["params"]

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

def robust_depth_from_mask(depth_frame, mask, max_samples=800):
    dw = depth_frame.get_width()
    dh = depth_frame.get_height()
    ys, xs = np.where(mask > 0)
    n = len(xs)
    if n == 0:
        return 0.0
    if n > max_samples:
        idx = np.random.choice(n, size=max_samples, replace=False)
        xs = xs[idx]
        ys = ys[idx]
    vals = []
    for u, v in zip(xs, ys):
        if 0 <= u < dw and 0 <= v < dh:
            d = float(depth_frame.get_distance(int(u), int(v)))
            if DEPTH_MIN_M <= d <= DEPTH_MAX_M:
                vals.append(d)
    return float(np.median(vals)) if vals else 0.0

def wait_for_stable_cam_point(pipeline, align, hsv_p, min_area, timeout_s,
                              filters=None,
                              stable_window=AUTO_STABLE_WINDOW, std_max=AUTO_STD_MAX_M):
    cam_hist = []
    t0 = time.time()
    while True:
        if (time.time() - t0) > timeout_s:
            return None

        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue
        if filters is not None:
            spat, temp, hole = filters
            depth_frame = spat.process(depth_frame)
            depth_frame = temp.process(depth_frame)
            depth_frame = hole.process(depth_frame).as_depth_frame()

        color = np.asanyarray(color_frame.get_data())
        mask = make_red_mask(color, hsv_p)
        center, area = contour_center_and_area(mask, min_area)

        if center is None:
            cam_hist.clear()
            cv2.putText(color, f"NO DETECTION area={area:.0f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                return None
            continue

        u, v = center
        d = robust_depth(depth_frame, u, v, win=2)
        if d <= 0:
            d = robust_depth_from_mask(depth_frame, mask, max_samples=MAX_SAMPLES_FROM_MASK)
        if d <= 0:
            cam_hist.clear()
            cv2.putText(color, "DEPTH INVALID",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.circle(color, (u, v), 10, (0,255,0), 2)
            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                return None
            continue

        p_cam = deproject(depth_frame, u, v, d)
        cam_hist.append(p_cam)
        if len(cam_hist) > stable_window:
            cam_hist = cam_hist[-stable_window:]

        std_norm = 0.0
        if len(cam_hist) >= stable_window:
            C = np.vstack(cam_hist)
            std_norm = float(np.linalg.norm(C.std(axis=0)))
            if std_norm < std_max:
                cv2.putText(color, f"STABLE std={std_norm:.4f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.circle(color, (u, v), 10, (0,255,0), 2)
                cv2.imshow("RGB", color)
                cv2.imshow("Mask", mask)
                cv2.waitKey(1)
                return np.median(C, axis=0)

        cv2.putText(color, f"STABILIZING std={std_norm:.4f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.circle(color, (u, v), 10, (0,255,0), 2)
        cv2.imshow("RGB", color)
        cv2.imshow("Mask", mask)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            return None

def deproject(depth_frame, u, v, d):
    intr = depth_frame.profile.as_video_stream_profile().intrinsics
    Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [int(u), int(v)], float(d))
    return np.array([Xc, Yc, Zc], dtype=np.float64)

# ------------------------
# solver
# ------------------------
def solve_T_tcp_cam(T_base_tcp_list, p_cam_list):
    """
    Solve:
      T_base_tcp_i * T_tcp_cam * p_cam_i ~= p_base_const
    Unknowns:
      T_tcp_cam (6 dof) and p_base_const (3 dof)
    We'll do a simple Gauss-Newton-ish loop without scipy to keep dependencies minimal.
    """
    # params: xi(6) for T_tcp_cam, and p_base(3)
    xi = np.zeros(6, dtype=np.float64)           # start at identity
    p_base = np.zeros(3, dtype=np.float64)       # unknown ball position

    def residuals(xi, p_base):
        T_tcp_cam = se3_from_vec(xi)
        errs = []
        for T_base_tcp, p_cam in zip(T_base_tcp_list, p_cam_list):
            p = np.ones(4); p[:3] = p_cam
            pb = (T_base_tcp @ T_tcp_cam @ p)[:3]
            errs.append(pb - p_base)
        return np.concatenate(errs, axis=0)

    # numeric Jacobian
    def jacobian(xi, p_base, eps=1e-6):
        r0 = residuals(xi, p_base)
        J = np.zeros((r0.size, 9), dtype=np.float64)
        for k in range(6):
            dxi = xi.copy(); dxi[k] += eps
            rk = residuals(dxi, p_base)
            J[:,k] = (rk - r0) / eps
        for k in range(3):
            dp = p_base.copy(); dp[k] += eps
            rk = residuals(xi, dp)
            J[:,6+k] = (rk - r0) / eps
        return r0, J

    # Gauss-Newton iterations
    for it in range(30):
        r0, J = jacobian(xi, p_base)
        # solve (J^T J) dx = -J^T r
        A = J.T @ J
        b = -J.T @ r0
        # damping
        A += 1e-6 * np.eye(A.shape[0])
        dx = np.linalg.solve(A, b)

        xi += dx[:6]
        p_base += dx[6:]

        rmse = np.sqrt(np.mean(r0**2))
        print(f"[iter {it:02d}] rmse={rmse:.6f} m  | step_norm={np.linalg.norm(dx):.3e}")
        if np.linalg.norm(dx) < 1e-8:
            break

    T_tcp_cam = se3_from_vec(xi)
    return T_tcp_cam, p_base

def solve_with_outlier_rejection(T_base_tcp_list, p_cam_list):
    idx = np.arange(len(p_cam_list))
    if len(idx) < MIN_INLIERS:
        raise RuntimeError(f"Need at least {MIN_INLIERS} samples for robust solve.")

    def solve_once(sub_idx):
        T_list = [T_base_tcp_list[i] for i in sub_idx]
        P_list = [p_cam_list[i] for i in sub_idx]
        T_tcp_cam, p_base = solve_T_tcp_cam(T_list, P_list)
        res = []
        for T_base_tcp, p_cam in zip(T_list, P_list):
            p = np.ones(4); p[:3] = p_cam
            pb = (T_base_tcp @ T_tcp_cam @ p)[:3]
            res.append(pb - p_base)
        res = np.vstack(res)
        res_norm = np.linalg.norm(res, axis=1)
        rmse = float(np.sqrt(np.mean(res_norm ** 2)))
        return T_tcp_cam, p_base, res_norm, rmse

    for it in range(MAX_OUTLIER_ITERS):
        T_tcp_cam, p_base, res_norm, rmse = solve_once(idx)
        med = float(np.median(res_norm))
        mad = float(np.median(np.abs(res_norm - med)))
        thresh = max(OUTLIER_MIN_THRESH_M, med + OUTLIER_MAD_SCALE * mad)
        keep_mask = res_norm <= thresh
        if np.all(keep_mask):
            return T_tcp_cam, p_base, idx, res_norm, rmse
        new_idx = idx[keep_mask]
        if len(new_idx) < MIN_INLIERS:
            return T_tcp_cam, p_base, idx, res_norm, rmse
        print(f"[outlier] iter={it} drop={len(idx)-len(new_idx)} thresh={thresh:.4f} m rmse={rmse:.4f} m")
        idx = new_idx

    return T_tcp_cam, p_base, idx, res_norm, rmse

# ------------------------
# main
# ------------------------
def main():
    arm_ip = os.environ.get("ARM_IP", "").strip()
    if not arm_ip:
        raise RuntimeError("ARM_IP not set. export ARM_IP=192.168.1.229")

    hsv_p = load_hsv_params(HSV_PATH)
    min_area = float(hsv_p.get("min_area", MIN_AREA_DEFAULT))
    print("Loaded HSV:", HSV_PATH, "min_area:", min_area)

    # RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)
    spat = rs.spatial_filter()
    spat.set_option(rs.option.filter_smooth_alpha, 0.5)
    spat.set_option(rs.option.filter_smooth_delta, 20)
    temp = rs.temporal_filter()
    temp.set_option(rs.option.filter_smooth_alpha, 0.4)
    temp.set_option(rs.option.filter_smooth_delta, 20)
    hole = rs.hole_filling_filter(2)

    # Arm
    arm = XArmAPI(arm_ip)
    arm.connect()
    arm.motion_enable(True)
    arm.clean_error()
    arm.clean_warn()
    arm.set_mode(0)
    arm.set_state(0)
    time.sleep(0.3)

    T_base_tcp_list = []
    p_cam_list = []

    try:
        if AUTO_MODE:
            print(f"\nAuto-capture {N_SAMPLES} samples.")
            print("Rule: DO NOT move the ball. Arm will move through pose_library.py")
            print("Press q in the image window to abort.\n")

            passes = 0
            while len(p_cam_list) < N_SAMPLES and passes < AUTO_MAX_PASSES:
                for name, joints in POSES_DEG:
                    if len(p_cam_list) >= N_SAMPLES:
                        break
                    print(f"[pose] {name} -> {joints}")
                    ret = arm.set_servo_angle(angle=joints, is_radian=False, wait=True, speed=10, mvacc=100)
                    if ret != 0:
                        print("[skip] move failed:", ret)
                        continue
                    time.sleep(SETTLE_S)

                    p_cam = wait_for_stable_cam_point(
                        pipeline, align, hsv_p, min_area,
                        timeout_s=AUTO_DETECT_TIMEOUT_S,
                        filters=(spat, temp, hole)
                    )
                    if p_cam is None:
                        print("[skip] no stable cam point")
                        continue

                    code, pose = arm.get_position(is_radian=False)
                    if code != 0 or pose is None:
                        print("[skip] get_position failed")
                        continue
                    x,y,z,r,p,w = pose
                    T_base_tcp = T_from_pose_mm_rpy_deg(x,y,z,r,p,w)

                    p_cam_list.append(p_cam)
                    T_base_tcp_list.append(T_base_tcp)

                    print(f"[cap {len(p_cam_list)}/{N_SAMPLES}] p_cam={p_cam}  tcp(mm)={(x,y,z)}")
                passes += 1
        else:
            print(f"\nCapture {N_SAMPLES} samples.")
            print("Rule: DO NOT move the ball. Move the arm to different views/poses.")
            print("Press SPACE to capture a sample, q to quit.\n")

            while len(p_cam_list) < N_SAMPLES:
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
                center, area = contour_center_and_area(mask, min_area)

                txt = f"samples={len(p_cam_list)}/{N_SAMPLES} area={area:.0f}"
                if center is not None:
                    u, v = center
                    d = robust_depth(depth_frame, u, v, win=2)
                    if d <= 0:
                        d = robust_depth_from_mask(depth_frame, mask, max_samples=MAX_SAMPLES_FROM_MASK)
                    if d > 0:
                        txt += f" d={d:.3f}m"
                        cv2.circle(color, (u, v), 10, (0,255,0), 2)
                    else:
                        txt += " DEPTH_INVALID"

                cv2.putText(color, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.imshow("RGB", color)
                cv2.imshow("Mask", mask)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key != 32:
                    continue

                if center is None:
                    print("[skip] no detection")
                    continue

                u, v = center
                d = robust_depth(depth_frame, u, v, win=2)
                if d <= 0:
                    d = robust_depth_from_mask(depth_frame, mask, max_samples=MAX_SAMPLES_FROM_MASK)
                if d <= 0:
                    print("[skip] depth invalid")
                    continue

                # ball point in camera
                p_cam = deproject(depth_frame, u, v, d)

                # current TCP pose in base
                code, pose = arm.get_position(is_radian=False)
                if code != 0 or pose is None:
                    print("[skip] get_position failed")
                    continue
                x,y,z,r,p,w = pose
                T_base_tcp = T_from_pose_mm_rpy_deg(x,y,z,r,p,w)

                p_cam_list.append(p_cam)
                T_base_tcp_list.append(T_base_tcp)

                print(f"[cap {len(p_cam_list)}/{N_SAMPLES}] d={d:.3f}m  p_cam={p_cam}  tcp(mm)={(x,y,z)}")
                time.sleep(SETTLE_S)

        if len(p_cam_list) < 6:
            print("Need at least ~6 samples. Exiting.")
            return

        print("\nSolving T_tcp_cam ...")
        T_tcp_cam, p_base, inlier_idx, res_norm, rmse = solve_with_outlier_rejection(
            T_base_tcp_list, p_cam_list
        )
        print(f"[solve] inliers={len(inlier_idx)}/{len(p_cam_list)} rmse={rmse:.4f} m")

        t_norm = float(np.linalg.norm(T_tcp_cam[:3, 3]))
        print(f"[solve] |t|={t_norm:.4f} m (max {MAX_TRANSLATION_M:.2f} m)")

        if (rmse > MAX_RMSE_M or t_norm > MAX_TRANSLATION_M) and not FORCE_SAVE:
            print("[WARN] Calibration looks unreliable. Not saving.")
            print("       Fix: recapture samples or set FORCE_SAVE=True to override.")
            return

        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        np.save(OUT_PATH, T_tcp_cam)
        print("\nSaved:", OUT_PATH)
        print("T_tcp_cam =\n", np.array_str(T_tcp_cam, precision=6, suppress_small=True))
        print("Estimated ball base position (m):", p_base)

    finally:
        try: pipeline.stop()
        except Exception: pass
        cv2.destroyAllWindows()
        try: arm.disconnect()
        except Exception: pass

if __name__ == "__main__":
    main()
