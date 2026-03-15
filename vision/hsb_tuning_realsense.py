import json
from pathlib import Path
import numpy as np
import cv2
import pyrealsense2 as rs
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "hsv_red_realsense.json"

W, H, FPS = 640, 480, 30

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def clamp_odd(k: int) -> int:
    k = max(1, int(k))
    if k % 2 == 0:
        k += 1
    return k

def make_trackbars():
    cv2.namedWindow("RGB", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)

    def tb(name, v, mx):
        cv2.createTrackbar(name, "Mask", v, mx, lambda x: None)

    tb("H1_min", 0, 179)
    tb("H1_max", 10, 179)
    tb("H2_min", 170, 179)
    tb("H2_max", 180, 179)
    tb("S_min", 120, 255)
    tb("S_max", 255, 255)
    tb("V_min", 70, 255)
    tb("V_max", 255, 255)

    tb("median_blur", 7, 31)
    tb("min_area", 600, 5000)

def read_trackbars():
    g = lambda n: cv2.getTrackbarPos(n, "Mask")
    p = {
        "H1_min": g("H1_min"),
        "H1_max": g("H1_max"),
        "H2_min": g("H2_min"),
        "H2_max": g("H2_max"),
        "S_min": g("S_min"),
        "S_max": g("S_max"),
        "V_min": g("V_min"),
        "V_max": g("V_max"),
        "median_blur": clamp_odd(max(3, g("median_blur"))),
        "min_area": max(0, g("min_area")),
    }
    return p

def detect_with_params(color_bgr, p):
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)

    lower1 = np.array([p["H1_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper1 = np.array([p["H1_max"], p["S_max"], p["V_max"]], dtype=np.uint8)
    lower2 = np.array([p["H2_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper2 = np.array([p["H2_max"], p["S_max"], p["V_max"]], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    mask = cv2.medianBlur(mask, p["median_blur"])

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask, None, 0

    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < float(p["min_area"]):
        return mask, None, area

    M = cv2.moments(c)
    if M["m00"] <= 1e-6:
        return mask, None, area

    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])
    return mask, (u, v), area

def main():
    print("=== RealSense HSV Tuning (RED object) ===")
    print("Keys: [s]=save  [q]=quit")
    print("Tune while looking at the 'Mask' window. You want the ball mostly white and background mostly black.\n")

    make_trackbars()

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    profile = pipeline.start(config)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            cf = frames.get_color_frame()
            if not cf:
                continue

            color = np.asanyarray(cf.get_data())
            p = read_trackbars()
            mask, center, area = detect_with_params(color, p)

            overlay = color.copy()
            if center is not None:
                u, v = center
                cv2.circle(overlay, (u, v), 7, (0, 255, 0), -1)
                status = f"DETECTED area={area:.0f} center=({u},{v})"
            else:
                status = f"NO DETECTION (largest_area={area:.0f})"

            cv2.putText(overlay, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(overlay, f"min_area={p['min_area']} blur={p['median_blur']}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.imshow("RGB", overlay)
            cv2.imshow("Mask", mask)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                payload = {
                    "source": "realsense_color",
                    "width": W,
                    "height": H,
                    "fps": FPS,
                    "saved_at": now(),
                    "params": p,
                }
                OUT_JSON.write_text(json.dumps(payload, indent=2))
                print(f"Saved HSV to: {OUT_JSON}")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
