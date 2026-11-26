"""Tracker / target lock on scripted boxes, skin mask, ROI validity, ITA, config."""

import numpy as np
import pytest

from facevitals.config import load_config
from facevitals.face import SimpleTracker, iou
from facevitals.roi import ROI_POLYGONS, ita_from_pixels, ita_stratum, measure_rois, skin_mask

CFG = load_config()
SKIN_BGR = (115, 140, 190)


def box(x, y, size=100.0):
    return (x, y, x + size, y + size)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def run(frames, stable=3, hold=0.2):
    tr = SimpleTracker(iou_min=0.2, stable_frames=stable, t_hold_sec=hold)
    return [tr.update(boxes, k / 30, (640, 480)) for k, boxes in enumerate(frames)]


def test_lock_hold_lose_relock():
    frames = [[box(270, 190)]] * 10 + [[]] * 3 + [[box(270, 190)]] * 5 + [[]] * 15 + [[box(270, 190)]] * 10
    out = run(frames)
    locked = [t is not None for t, _ in out]
    resets = [k for k, (_, r) in enumerate(out) if r]
    assert locked.index(True) == 2  # seen 3 frames -> locked
    assert all(locked[10:13])  # missing 0.1 s < hold time: still locked
    assert not any(locked[25:33])  # missing longer: lost
    assert resets[0] == 2 and len(resets) == 3  # lock, loss, relock all reset the buffers


def test_target_is_large_central_face():
    out = run([[box(20, 20, 60), box(250, 170, 140)]] * 5)
    target = next(t for t, _ in out if t is not None)
    assert target.box[0] > 200


def test_ids_stay_with_moving_faces():
    tr = SimpleTracker(0.2, 3, 1.0)
    for k in range(20):
        tr.update([box(100 + 2 * k, 100), box(400 - 2 * k, 100)], k / 30, (640, 480))
    left = min(tr.tracks, key=lambda t: t.box[0])
    assert sorted(t.track_id for t in tr.tracks) == [1, 2] and left.track_id == 1


def test_skin_mask():
    img = np.zeros((4, 4, 3), np.uint8)
    img[0], img[1], img[2], img[3] = SKIN_BGR, (60, 60, 60), (200, 120, 40), (255, 255, 255)
    m = skin_mask(img, CFG.roi)
    assert m[0].all() and not m[1:].any()  # skin yes; grey wall, blue shirt, shine no


def landmarks_at(name, x0, y0, size):
    """Put the ROI's polygon points on a circle inside the square (x0, y0, size)."""
    lm = np.zeros((478, 2), np.float32)
    idx = list(ROI_POLYGONS[name])
    a = np.linspace(0, 2 * np.pi, len(idx), endpoint=False)
    lm[idx] = np.column_stack(
        [x0 + size / 2 + 0.45 * size * np.cos(a), y0 + size / 2 + 0.45 * size * np.sin(a)]
    )
    return lm


def test_roi_valid_on_skin_invalid_off_skin():
    img = np.full((200, 200, 3), 60, np.uint8)
    img[20:80, 20:80] = SKIN_BGR
    cfg = load_config(overrides={"roi": {"names": ["forehead"]}}).roi
    on, pixels = measure_rois(img, landmarks_at("forehead", 20, 20, 60), cfg)
    assert on["forehead"].valid and len(pixels) > 0
    np.testing.assert_allclose(on["forehead"].mean_rgb, SKIN_BGR[::-1])  # RGB order, raw values
    off, _ = measure_rois(img, landmarks_at("forehead", 120, 120, 60), cfg)
    assert not off["forehead"].valid
    none, _ = measure_rois(img, None, cfg)
    assert not none["forehead"].valid


def test_ita():
    light = ita_from_pixels(np.full((10, 3), (190, 205, 235), np.uint8))
    dark = ita_from_pixels(np.full((10, 3), (40, 60, 95), np.uint8))
    assert light > dark
    assert ita_stratum(60.0) == "I" and ita_stratum(-40.0) == "VI" and ita_stratum(None) == "unknown"


def test_config_rejects_typos():
    assert load_config(overrides={"signals": {"fs_hz": 25.0}}).signals.fs_hz == 25.0
    with pytest.raises(KeyError, match="signals.fs_hzz"):
        load_config(overrides={"signals": {"fs_hzz": 25.0}})
