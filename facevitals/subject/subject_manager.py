"""Subject manager: detect -> track -> lock, once per frame.

Stage: 2. Constraint: C3.
Inputs: ``Frame``. Outputs: ``SubjectState`` (target box, track ID, lock state, events).

Why: one object owns everything about "who are we measuring". The rest of the
pipeline only reads ``SubjectState`` and reacts to its events.

Extension points:
    * ``detect()`` is the single entry to the detector (pass 3: enhanced-copy
      detection, i.e. gamma/CLAHE on a *copy* of the frame, goes here).
    * Detection scheduling (every N frames + events) lives in ``_should_detect``.
"""

from __future__ import annotations

import numpy as np

from facevitals.core.config import SubjectConfig
from facevitals.core.registry import DETECTORS
from facevitals.core.types import Detection, Frame, LockState, SubjectState
from facevitals.subject.detectors.base import FaceDetector
from facevitals.subject.target_lock import TargetLock
from facevitals.subject.tracker import Tracker


class SubjectManager:
    def __init__(self, cfg: SubjectConfig, detector: FaceDetector | None = None) -> None:
        self.cfg = cfg
        self.detector = detector or DETECTORS.create(cfg.detector.name, **cfg.detector.params)
        self.reset()

    def reset(self) -> None:
        """Forget all tracks and the target (new recording). The detector model is kept."""
        self.tracker = Tracker(self.cfg.tracker)
        self.lock = TargetLock(self.cfg.lock)
        self.last_detections: list[Detection] = []  # for the debug overlay

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        """Run the detector. Pass 3 will run it on an enhanced copy here."""
        return self.detector.detect(image_bgr)

    def step(self, frame: Frame) -> SubjectState:
        detections = None
        if self._should_detect(frame.index):
            detections = self.detect(frame.image_bgr)
            self.last_detections = detections
        tracks = self.tracker.step(detections)
        h, w = frame.image_bgr.shape[:2]
        state, target, events = self.lock.update(tracks, (w, h), frame.t_sec)
        if target is None:
            return SubjectState(None, None, 0.0, state, events)
        return SubjectState(target.bbox, target.track_id, target.score, state, events)

    def _should_detect(self, frame_index: int) -> bool:
        if self.lock.state != LockState.LOCKED:
            return True
        target = self.tracker.get(self.lock.target_id) if self.lock.target_id else None
        if target is None or target.misses > 0:
            return True  # event: target unmatched -> detect every frame
        return frame_index % self.cfg.detect_every_n == 0
