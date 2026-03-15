import json
from pathlib import Path
import numpy as np
import cv2
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
HSV_JSON = ROOT / "hsv_red_realsense.json"
T_PATH = ROOT / "data" / "calibration" / "T_base_cam.npy"

W, H, FPS = 640, 480, 30

def load_hsv():
    cfg = json.loads(HSV_JSON.read_text())
    p = cfg["params"]
    return cfg, p

def detect_red_center(color_bgr, p):
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)

    lower1 = np.array([p["H1_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper1 = np.array([p["H1_max"], p["S_max"], p["V_max"]], dtype=np.uint8)
    lower2 = np.array([p["H2_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper2 = np.array([p["H2_max"], p["S_max"], p["V_max"]], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    k = int(p.get("median_blur", 7))
    if k % 2 == 0:
        k += 1
    mask = cv2.medianBlur(mask, max(3, k))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < float(p.get("min_area", 500)):
        return None, mask

    M = cv2.moments(c)
    if M["m00"] <= 1e-6:
        return None, mask

    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])
    return (u, v), mask

def robust_depth(depth_frame, u, v, win=3):
    d = float(depth_frame.get_distance(u, v))
    if d > 0:
        return d
    vals = []
    for du in range(-win, win + 1):
        for dv in range(-win, win + 1):
            uu, vv = u + du, v + dv
            if 0 <= uu < W and 0 <= vv < H:
                dd = float(depth_frame.get_distance(uu, vv))
                if dd > 0:
                    vals.append(dd)
    return float(np.median(vals)) if vals else 0.0

def cam_to_base(T, p_cam):
    p = np.array([p_cam[0], p_cam[1], p_cam[2], 1.0], dtype=np.float64)
    pb = T @ p
    return pb[:3]

def main():
    if not HSV_JSON.exists():
        raise FileNotFoundError(f"Missing {HSV_JSON}. Run vision/hsb_tuning.py and press 's'.")

    if not T_PATH.exists():
        raise FileNotFoundError(f"Missing {T_PATH}. Run calibration first to generate T_base_cam.npy")

    cfg, p = load_hsv()
    print("Loaded HSV config:", HSV_JSON)
    print("device_index:", cfg.get("device_index"))
    print("min_area:", p.get("min_area"))

    T = np.load(T_PATH).astype(np.float64)
    print("Loaded T_base_cam:", T_PATH)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color = np.asanyarray(color_frame.get_data())
            center, mask = detect_red_center(color, p)

            if center is not None:
                u, v = center
                d = robust_depth(depth_frame, u, v, win=3)

                if d > 0:
                    intr = color_frame.profile.as_video_stream_profile().intrinsics
                    Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [u, v], d)
                    p_cam = np.array([Xc, Yc, Zc], dtype=np.float64)
                    p_base = cam_to_base(T, p_cam)

                    cv2.circle(color, (u, v), 6, (0, 255, 0), -1)
                    cv2.putText(color, f"Cam XYZ: {p_cam[0]:.3f},{p_cam[1]:.3f},{p_cam[2]:.3f} m",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                    cv2.putText(color, f"Base XYZ: {p_base[0]:.3f},{p_base[1]:.3f},{p_base[2]:.3f} m",
                                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

                    print(f"Cam XYZ (m):  {p_cam}")
                    print(f"Base XYZ (m): {p_base}")
                    print("-"*60)

            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)

            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
