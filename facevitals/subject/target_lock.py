"""Target designation and lock state machine (pass-1 version).

Stage: 2 (subject manager). Constraint: C3 (isolate a designated target).
Inputs: current tracks, frame size, frame time.
Outputs: lock state, target track ID, and events (TARGET_ACQUIRED / TARGET_LOST
/ BUFFER_RESET).

States and transitions (pass 1):

    SEARCHING --stable face found--> LOCKED            [TARGET_ACQUIRED, BUFFER_RESET]
    LOCKED    --unmatched > t_hold--> LOST              [TARGET_LOST, BUFFER_RESET]
    LOST      --stable face found--> LOCKED            [TARGET_ACQUIRED, BUFFER_RESET]

    While LOCKED, a target that is unmatched for less than t_hold stays LOCKED
    (its box is the Kalman prediction). This is the pass-1 stand-in for HOLD.

Why BUFFER_RESET on every (re)acquisition: hard rule 3. Signal from a
different face (or from the same face after a long gap) must never be mixed
into one window.

Extension point (pass 3): HOLD, REACQUIRING and SWITCH_SUSPECTED (re-ID) are
added inside this class; the rest of the pipeline only sees states and events.
"""

from __future__ import annotations

import numpy as np

from facevitals.core.config import TargetLockConfig
from facevitals.core.log import get_logger
from facevitals.core.types import LockState, SubjectEvent
from facevitals.subject.tracker import Track

_log = get_logger("subject")


def candidate_score(track: Track, frame_wh: tuple[int, int], center_weight: float) -> float:
    """Prefer large, central faces. Both terms are normalised to about 0-1."""
    w, h = frame_wh
    x0, y0, x1, y1 = track.bbox
    area_frac = max(0.0, (x1 - x0) * (y1 - y0)) / (w * h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dist = np.hypot((cx - w / 2) / (w / 2), (cy - h / 2) / (h / 2)) / np.sqrt(2)
    # sqrt makes the area term grow like the face *size*, comparable to distance.
    return float(np.sqrt(area_frac) - center_weight * dist)


class TargetLock:
    def __init__(self, cfg: TargetLockConfig) -> None:
        self.cfg = cfg
        self.state = LockState.SEARCHING
        self.target_id: int | None = None
        self._last_matched_t: float | None = None

    def update(
        self, tracks: list[Track], frame_wh: tuple[int, int], t_sec: float
    ) -> tuple[LockState, Track | None, tuple[SubjectEvent, ...]]:
        if self.state == LockState.LOCKED:
            return self._update_locked(tracks, t_sec)
        return self._try_acquire(tracks, frame_wh, t_sec)

    def _update_locked(
        self, tracks: list[Track], t_sec: float
    ) -> tuple[LockState, Track | None, tuple[SubjectEvent, ...]]:
        target = next((t for t in tracks if t.track_id == self.target_id), None)
        # misses == 0: matched on the last frame the detector ran (frames where
        # the detector was skipped do not count as misses).
        if target is not None and target.misses == 0:
            self._last_matched_t = t_sec
        assert self._last_matched_t is not None
        if target is None or t_sec - self._last_matched_t > self.cfg.t_hold_sec:
            _log.info("Target %s lost at t=%.2f s", self.target_id, t_sec)
            self.state, self.target_id = LockState.LOST, None
            return self.state, None, (SubjectEvent.TARGET_LOST, SubjectEvent.BUFFER_RESET)
        return self.state, target, ()

    def _try_acquire(
        self, tracks: list[Track], frame_wh: tuple[int, int], t_sec: float
    ) -> tuple[LockState, Track | None, tuple[SubjectEvent, ...]]:
        stable = [t for t in tracks if t.hits >= self.cfg.stable_frames and t.misses == 0]
        if not stable:
            return self.state, None, ()
        best = max(stable, key=lambda t: candidate_score(t, frame_wh, self.cfg.center_weight))
        self.state, self.target_id, self._last_matched_t = LockState.LOCKED, best.track_id, t_sec
        _log.info("Locked on track %d at t=%.2f s", best.track_id, t_sec)
        return self.state, best, (SubjectEvent.TARGET_ACQUIRED, SubjectEvent.BUFFER_RESET)
