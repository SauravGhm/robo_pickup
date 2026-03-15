from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Detection:
    label: str
    score: float
    bbox_xyxy: Tuple[int, int, int, int]
    mask: Optional[np.ndarray]
    center_uv: Tuple[int, int]


class Detector:
    def detect(self, bgr_image: np.ndarray) -> List[Detection]:
        raise NotImplementedError
