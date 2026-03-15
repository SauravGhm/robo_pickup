#!/usr/bin/env python3
import os
import json
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[2]
HSV_PATH = ROOT / "hsv_red.json"
OUT_DIR = ROOT / "data" / "vision" / "yolo"

W, H, FPS = 640, 480, 30
MIN_AREA = 150
CAPTURE_EVERY = 10  # frames
MAX_IMAGES = 500


def load_hsv():
    cfg = json.loads(HSV_PATH.read_text())
    p = cfg.get("params", cfg)
    return p


def make_mask(bgr, p):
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


def contour_to_yolo_bbox(contour, w, h):
    x, y, bw, bh = cv2.boundingRect(contour)
    xc = (x + bw / 2) / w
    yc = (y + bh / 2) / h
    bw_n = bw / w
    bh_n = bh / h
    return xc, yc, bw_n, bh_n


def ensure_dirs():
    for split in ["train", "val"]:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    data_yaml = OUT_DIR / "data.yaml"
    if not data_yaml.exists():
        data_yaml.write_text(
            "path: data/vision/yolo\ntrain: images/train\nval: images/val\nnames:\n  0: red_ball\n"
        )


def main():
    ensure_dirs()
    p = load_hsv()

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    pipeline.start(config)

    count = 0
    frame_idx = 0
    try:
        while count < MAX_IMAGES:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            mask = make_mask(color, p)

            if frame_idx % CAPTURE_EVERY == 0:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                labels = []
                for c in contours:
                    area = float(cv2.contourArea(c))
                    if area < MIN_AREA:
                        continue
                    xc, yc, bw, bh = contour_to_yolo_bbox(c, W, H)
                    labels.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                split = "train" if (count % 5) != 0 else "val"
                img_path = OUT_DIR / "images" / split / f"frame_{count:06d}.jpg"
                lbl_path = OUT_DIR / "labels" / split / f"frame_{count:06d}.txt"
                cv2.imwrite(str(img_path), color)
                lbl_path.write_text("\n".join(labels))
                count += 1

            cv2.imshow("RGB", color)
            cv2.imshow("Mask", mask)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break
            frame_idx += 1

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
