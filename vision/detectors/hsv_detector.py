import json
from pathlib import Path
from typing import List

import cv2
import numpy as np

from .base import Detection, Detector


class HSVRedDetector(Detector):
    def __init__(self, hsv_json_path: str, min_area: float = 150.0):
        self.hsv_json_path = Path(hsv_json_path)
        self.min_area = float(min_area)
        self._params = self._load_params()

    def _load_params(self):
        cfg = json.loads(self.hsv_json_path.read_text())
        p = cfg.get("params", cfg)
        p = dict(p)
        p.setdefault("min_area", self.min_area)
        return p

    def _make_mask(self, bgr):
        p = self._params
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

    def detect(self, bgr_image: np.ndarray) -> List[Detection]:
        mask = self._make_mask(bgr_image)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: List[Detection] = []
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < float(self._params.get("min_area", self.min_area)):
                continue
            x, y, w, h = cv2.boundingRect(c)
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            u = int(M["m10"] / M["m00"])
            v = int(M["m01"] / M["m00"])
            dets.append(
                Detection(
                    label="red_ball",
                    score=1.0,
                    bbox_xyxy=(x, y, x + w, y + h),
                    mask=mask,
                    center_uv=(u, v),
                )
            )
        return dets
