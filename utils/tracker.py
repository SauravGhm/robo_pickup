from dataclasses import dataclass
from typing import Dict, List, Tuple
import time
import numpy as np


@dataclass
class Track:
    track_id: int
    xy: Tuple[float, float]
    last_seen: float


class SimpleXYTracker:
    def __init__(self, max_dist_mm: float = 60.0, max_age_s: float = 1.0):
        self.max_dist_mm = float(max_dist_mm)
        self.max_age_s = float(max_age_s)
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, points_xy_mm: List[Tuple[float, float]]) -> List[int]:
        now = time.time()
        assigned_ids = [-1] * len(points_xy_mm)
        if not self._tracks:
            for i, xy in enumerate(points_xy_mm):
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = Track(tid, xy, now)
                assigned_ids[i] = tid
            return assigned_ids

        track_ids = list(self._tracks.keys())
        track_xy = np.array([self._tracks[tid].xy for tid in track_ids], dtype=np.float64)
        pts = np.array(points_xy_mm, dtype=np.float64) if points_xy_mm else np.zeros((0, 2))

        if len(pts) == 0:
            self._prune(now)
            return assigned_ids

        # Greedy assignment by nearest neighbor
        used_tracks = set()
        for i, p in enumerate(pts):
            dists = np.linalg.norm(track_xy - p, axis=1)
            j = int(np.argmin(dists))
            if dists[j] <= self.max_dist_mm and track_ids[j] not in used_tracks:
                tid = track_ids[j]
                used_tracks.add(tid)
                self._tracks[tid] = Track(tid, (float(p[0]), float(p[1])), now)
                assigned_ids[i] = tid
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = Track(tid, (float(p[0]), float(p[1])), now)
                assigned_ids[i] = tid

        self._prune(now)
        return assigned_ids

    def _prune(self, now):
        dead = [tid for tid, tr in self._tracks.items() if (now - tr.last_seen) > self.max_age_s]
        for tid in dead:
            del self._tracks[tid]
