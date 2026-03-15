# vision/hsb_tuning.py
"""
HSV (H,S,V) tuning tool for detecting a red object (ball/apple).

Fixes your exact error:
- OpenCV on your machine can't reliably open V4L2 devices "by name" (e.g. "/dev/video6").
- So this script opens by INDEX (e.g. 6) using CAP_V4L2.

Usage:
  cd ~/xarm_apple_pickup
  source .venv/bin/activate
  python vision/hsb_tuning.py

Keys:
  s  -> save current thresholds to data/vision/hsv_red.json
  q  -> quit

Notes:
- For /dev/video6, set DEVICE_INDEX = 6.
- If camera is busy, run:  lsof /dev/video6
"""

import os
import json
import time
import cv2
import numpy as np
from pathlib import Path

# -----------------------------
# CONFIG
# -----------------------------
DEVICE_INDEX = 6          # /dev/video6 -> index 6
USE_V4L2 = True           # force CAP_V4L2 backend
W, H, FPS = 640, 480, 30

# Output config path
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "vision"
OUT_JSON = OUT_DIR / "hsv_red.json"

# Default starting values (reasonable for indoor lighting)
DEFAULTS = {
    "H1_min": 0,   "H1_max": 10,
    "H2_min": 170, "H2_max": 180,
    "S_min": 120,  "S_max": 255,
    "V_min": 70,   "V_max": 255,
    "median_blur": 7,
    "min_area": 800,
}

# -----------------------------
# HELPERS
# -----------------------------
def _clamp_odd(x: int, lo: int = 1, hi: int = 31) -> int:
    x = max(lo, min(hi, int(x)))
    if x % 2 == 0:
        x += 1
        if x > hi:
            x -= 2
    return x

def make_mask(hsv: np.ndarray, p: dict) -> np.ndarray:
    lower1 = np.array([p["H1_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper1 = np.array([p["H1_max"], p["S_max"], p["V_max"]], dtype=np.uint8)

    lower2 = np.array([p["H2_min"], p["S_min"], p["V_min"]], dtype=np.uint8)
    upper2 = np.array([p["H2_max"], p["S_max"], p["V_max"]], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    k = _clamp_odd(p["median_blur"], 1, 31)
    if k > 1:
        mask = cv2.medianBlur(mask, k)

    return mask

def find_best_contour(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    return c, area

def draw_overlay(frame_bgr: np.ndarray, mask: np.ndarray, params: dict) -> np.ndarray:
    out = frame_bgr.copy()
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    c, area = find_best_contour(mask)

    status = f"area={int(area)}  min_area={params['min_area']}"
    color = (0, 255, 0) if area >= params["min_area"] else (0, 0, 255)

    if c is not None and area >= params["min_area"]:
        M = cv2.moments(c)
        if M["m00"] != 0:
            u = int(M["m10"] / M["m00"])
            v = int(M["m01"] / M["m00"])
            cv2.circle(out, (u, v), 8, (0, 255, 0), -1)
            cv2.drawContours(out, [c], -1, (255, 255, 255), 2)
            status += f"  DETECTED center=({u},{v})"
        else:
            status += "  moments=0"
    else:
        status += "  NO DETECTION"

    cv2.putText(out, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Show current HSV params on screen (small)
    txt2 = (
        f"H1[{params['H1_min']},{params['H1_max']}] "
        f"H2[{params['H2_min']},{params['H2_max']}] "
        f"S[{params['S_min']},{params['S_max']}] "
        f"V[{params['V_min']},{params['V_max']}] "
        f"blur={_clamp_odd(params['median_blur'])}"
    )
    cv2.putText(out, txt2, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return out

def save_params(params: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "device_index": DEVICE_INDEX,
        "width": W,
        "height": H,
        "fps": FPS,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params": params,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n✅ Saved HSV config to: {OUT_JSON}\n")

def open_camera():
    backend = cv2.CAP_V4L2 if USE_V4L2 else 0
    cap = cv2.VideoCapture(DEVICE_INDEX, backend)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index={DEVICE_INDEX}. "
            f"If this is /dev/video6, ensure nothing is using it: `lsof /dev/video6`"
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(W))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(H))
    cap.set(cv2.CAP_PROP_FPS, float(FPS))
    return cap

# -----------------------------
# MAIN
# -----------------------------
def main():
    print("\n=== HSV TUNING (RED OBJECT) ===")
    print(f"Opening camera by INDEX: {DEVICE_INDEX} (expected /dev/video{DEVICE_INDEX})")
    print("Keys: [s]=save  [q]=quit\n")

    cap = open_camera()

    # Trackbar window
    cv2.namedWindow("controls", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("controls", 520, 420)

    # Create trackbars
    def tb(name, val, maxv):
        cv2.createTrackbar(name, "controls", int(val), int(maxv), lambda _: None)

    tb("H1_min", DEFAULTS["H1_min"], 180)
    tb("H1_max", DEFAULTS["H1_max"], 180)
    tb("H2_min", DEFAULTS["H2_min"], 180)
    tb("H2_max", DEFAULTS["H2_max"], 180)
    tb("S_min",  DEFAULTS["S_min"], 255)
    tb("S_max",  DEFAULTS["S_max"], 255)
    tb("V_min",  DEFAULTS["V_min"], 255)
    tb("V_max",  DEFAULTS["V_max"], 255)
    tb("median_blur", DEFAULTS["median_blur"], 31)
    tb("min_area", DEFAULTS["min_area"], 20000)

    # Display windows
    cv2.namedWindow("RGB", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Overlay", cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                # If capture fails, keep trying
                cv2.waitKey(1)
                continue

            # Collect params from sliders
            params = {
                "H1_min": cv2.getTrackbarPos("H1_min", "controls"),
                "H1_max": cv2.getTrackbarPos("H1_max", "controls"),
                "H2_min": cv2.getTrackbarPos("H2_min", "controls"),
                "H2_max": cv2.getTrackbarPos("H2_max", "controls"),
                "S_min":  cv2.getTrackbarPos("S_min", "controls"),
                "S_max":  cv2.getTrackbarPos("S_max", "controls"),
                "V_min":  cv2.getTrackbarPos("V_min", "controls"),
                "V_max":  cv2.getTrackbarPos("V_max", "controls"),
                "median_blur": _clamp_odd(cv2.getTrackbarPos("median_blur", "controls")),
                "min_area": cv2.getTrackbarPos("min_area", "controls"),
            }

            # Ensure mins <= maxs
            params["H1_min"], params["H1_max"] = min(params["H1_min"], params["H1_max"]), max(params["H1_min"], params["H1_max"])
            params["H2_min"], params["H2_max"] = min(params["H2_min"], params["H2_max"]), max(params["H2_min"], params["H2_max"])
            params["S_min"],  params["S_max"]  = min(params["S_min"],  params["S_max"]),  max(params["S_min"],  params["S_max"])
            params["V_min"],  params["V_max"]  = min(params["V_min"],  params["V_max"]),  max(params["V_min"],  params["V_max"])

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = make_mask(hsv, params)
            overlay = draw_overlay(frame, mask, params)

            cv2.imshow("RGB", frame)
            cv2.imshow("Mask", mask)
            cv2.imshow("Overlay", overlay)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                save_params(params)

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
