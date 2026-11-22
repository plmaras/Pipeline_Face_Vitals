"""Tracker and target-lock state machine on scripted box sequences."""

from __future__ import annotations

from facevitals.core.config import TargetLockConfig, TrackerConfig
from facevitals.core.types import Detection, LockState, SubjectEvent
from facevitals.subject.target_lock import TargetLock
from facevitals.subject.tracker import Tracker, iou


def det(x: float, y: float, size: float = 100.0) -> Detection:
    return Detection((x, y, x + size, y + size), 0.9)


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_ids_persist_for_two_moving_faces() -> None:
    tr = Tracker(TrackerConfig())
    for k in range(20):
        tracks = tr.step([det(100 + 2 * k, 100), det(400 - 2 * k, 100)])
    ids = sorted(t.track_id for t in tracks)
    assert ids == [1, 2]
    left = min(tracks, key=lambda t: t.bbox[0])
    assert left.track_id == 1


def test_track_survives_short_miss_and_dies_after_max_misses() -> None:
    cfg = TrackerConfig(max_misses=3)
    tr = Tracker(cfg)
    for _ in range(5):
        tr.step([det(100, 100)])
    for _ in range(3):
        assert len(tr.step([])) == 1  # missed, but kept
    tr.step([det(100, 100)])
    assert [t.track_id for t in tr.tracks] == [1]  # same ID after the gap
    for _ in range(4):
        tr.step([])
    assert tr.tracks == []


def test_no_detector_run_does_not_count_as_miss() -> None:
    tr = Tracker(TrackerConfig(max_misses=1))
    tr.step([det(100, 100)])
    for _ in range(10):
        tr.step(None)
    assert len(tr.tracks) == 1 and tr.tracks[0].misses == 0


LOCK_CFG = TargetLockConfig(stable_frames=3, t_hold_sec=0.2)


def _run_lock(boxes_per_frame):
    tr, lock, out = Tracker(TrackerConfig()), TargetLock(LOCK_CFG), []
    for k, dets in enumerate(boxes_per_frame):
        tracks = tr.step(dets)
        out.append(lock.update(tracks, (640, 480), t_sec=k / 30))
    return out


def test_lock_acquire_hold_lose_reacquire() -> None:
    frames = (
        [[det(270, 190)]] * 10
        + [[]] * 3
        + [[det(270, 190)]] * 5
        + [[]] * 15
        + [[det(270, 190)]] * 10
    )
    out = _run_lock(frames)
    states = [s for s, _, _ in out]
    events = [e for _, _, e in out]
    first_lock = states.index(LockState.LOCKED)
    assert first_lock == 2  # stable after 3 matched frames
    assert SubjectEvent.BUFFER_RESET in events[first_lock]
    assert all(s == LockState.LOCKED for s in states[10:13])  # 3 frames = 0.1 s < t_hold
    assert LockState.LOST in states[18:33]  # long gap -> LOST
    lost_at = states.index(LockState.LOST)
    assert (
        SubjectEvent.TARGET_LOST in events[lost_at] and SubjectEvent.BUFFER_RESET in events[lost_at]
    )
    relock = states.index(LockState.LOCKED, lost_at)
    assert SubjectEvent.BUFFER_RESET in events[relock]


def test_lock_prefers_large_central_face() -> None:
    frames = [[det(20, 20, 60), det(250, 170, 140)]] * 5
    out = _run_lock(frames)
    _, target, _ = next(o for o in out if o[0] == LockState.LOCKED)
    assert target.bbox[0] > 200  # the big central face, not the small corner one
