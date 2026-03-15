from typing import List, Optional

import numpy as np

from .base import Detection, Detector


class YOLODetector(Detector):
    def __init__(self, model_path: str, class_name: str = "red_ball", conf: float = 0.35):
        self.model_path = model_path
        self.class_name = class_name
        self.conf = float(conf)
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from ultralytics import YOLO
            except Exception as e:
                raise RuntimeError(
                    "ultralytics not installed. Install with: pip install ultralytics"
                ) from e
            self._model = YOLO(self.model_path)
        return self._model

    def detect(self, bgr_image: np.ndarray) -> List[Detection]:
        model = self._load()
        results = model.predict(bgr_image, conf=self.conf, verbose=False)
        dets: List[Detection] = []
        if not results:
            return dets
        r = results[0]
        names = r.names if hasattr(r, "names") else {}
        boxes = r.boxes
        if boxes is None:
            return dets
        for i in range(len(boxes)):
            b = boxes[i]
            cls_id = int(b.cls[0]) if hasattr(b, "cls") else -1
            label = names.get(cls_id, str(cls_id))
            if self.class_name and label != self.class_name:
                continue
            conf = float(b.conf[0]) if hasattr(b, "conf") else 1.0
            xyxy = b.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = map(int, xyxy)
            u = int((x1 + x2) / 2)
            v = int((y1 + y2) / 2)
            dets.append(
                Detection(
                    label=label,
                    score=conf,
                    bbox_xyxy=(x1, y1, x2, y2),
                    mask=None,
                    center_uv=(u, v),
                )
            )
        return dets
