"""Multi-face tracker: Kalman box per track + IoU / Hungarian association.

Stage: 2 (subject manager). Constraint: C3 (multi-face).
Inputs: detections for a frame (or None when the detector did not run).
Outputs: the list of current tracks with stable integer IDs.

Why: the target must keep its identity while bystanders come and go. Each
face gets a track ID; the target lock (target_lock.py) refers to that ID.

Extension points (pass 3):
    * ``association_cost`` is the single place where the cost is defined.
      Pass 3 adds appearance-embedding and histogram terms there
      (C = a(1-IoU) + b(1-cos) + c*d_hist).
    * ByteTrack two-stage matching will wrap ``Tracker.step``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from facevitals.core.config import TrackerConfig
from facevitals.core.types import BBoxXYXY, Detection
from facevitals.subject.kalman_box import KalmanBox


def iou(a: BBoxXYXY, b: BBoxXYXY) -> float:
    """Intersection over union of two boxes (0-1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def association_cost(track_boxes: list[BBoxXYXY], det_boxes: list[BBoxXYXY]) -> np.ndarray:
    """Cost matrix (n_tracks, n_dets): 1 - IoU. Lower is better."""
    cost = np.ones((len(track_boxes), len(det_boxes)))
    for i, tb in enumerate(track_boxes):
        for j, db in enumerate(det_boxes):
            cost[i, j] = 1.0 - iou(tb, db)
    return cost


@dataclass
class Track:
    track_id: int
    kf: KalmanBox
    hits: int = 1  # number of frames with a matched detection
    misses: int = 0  # consecutive frames without a match (reset on match)
    score: float = 0.0  # last detection score
    matched_this_frame: bool = True

    @property
    def bbox(self) -> BBoxXYXY:
        return self.kf.bbox


class Tracker:
    """SORT-style tracker. Call ``step()`` exactly once per frame."""

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        self.tracks: list[Track] = []
        self._next_id = 1

    def step(self, detections: list[Detection] | None) -> list[Track]:
        """Advance all tracks by one frame.

        Args:
            detections: this frame's detections, or None if the detector was not
                run on this frame (tracks are only predicted, misses not counted).
        """
        for track in self.tracks:
            track.kf.predict()
            track.matched_this_frame = False
        if detections is None:
            return list(self.tracks)

        matches, unmatched_dets = self._associate(detections)
        for t_idx, d_idx in matches:
            track, det = self.tracks[t_idx], detections[d_idx]
            track.kf.update(det.bbox_xyxy)
            track.hits += 1
            track.misses = 0
            track.score = det.score
            track.matched_this_frame = True
        for track in self.tracks:
            if not track.matched_this_frame:
                track.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.cfg.max_misses]
        for d_idx in unmatched_dets:
            self._start_track(detections[d_idx])
        return list(self.tracks)

    def _associate(self, detections: list[Detection]) -> tuple[list[tuple[int, int]], list[int]]:
        if not self.tracks or not detections:
            return [], list(range(len(detections)))
        cost = association_cost([t.bbox for t in self.tracks], [d.bbox_xyxy for d in detections])
        rows, cols = linear_sum_assignment(cost)
        max_cost = 1.0 - self.cfg.iou_min
        matches = [(r, c) for r, c in zip(rows, cols, strict=True) if cost[r, c] <= max_cost]
        matched_dets = {c for _, c in matches}
        return matches, [j for j in range(len(detections)) if j not in matched_dets]

    def _start_track(self, det: Detection) -> None:
        kf = KalmanBox(det.bbox_xyxy, self.cfg.process_noise, self.cfg.measurement_noise)
        self.tracks.append(Track(self._next_id, kf, score=det.score))
        self._next_id += 1

    def get(self, track_id: int) -> Track | None:
        return next((t for t in self.tracks if t.track_id == track_id), None)
