"""Whole pipeline on synthetic video with a known HR.

Most tests replace the face stage with a stand-in (no models needed): the
"forehead" is the synthetic skin square. The last test runs the real models on
a face photo you provide (never commit face images):
    FACEVITALS_TEST_FACE=/path/to/face.png pytest tests/test_pipeline.py
"""

import os

import numpy as np
import pytest

from facevitals.config import load_config
from facevitals.face import FaceResult
from facevitals.pipeline import HrRecord, Pipeline, process_video
from facevitals.roi import RoiSample
from facevitals.synthetic import patch_box, synthetic_frames

CFG = load_config()
W, H = 96, 72


class StandInFace:
    """Always locked on one face; reset on the first frame like the real tracker."""

    def reset(self):
        self.first = True

    def step(self, image, t):
        reset, self.first = self.first, False
        return FaceResult(True, (0, 0, W, H), 1, np.zeros((478, 2)), reset)


def patch_rois(occlude_cheeks=False):
    def measure(image, landmarks, cfg):
        x0, y0, x1, y1 = patch_box(W, H)
        px = image[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2].reshape(-1, 3)
        out = {"forehead": RoiSample(px.mean(axis=0)[::-1].astype(float), len(px), 1.0, True)}
        if occlude_cheeks:  # e.g. a face mask
            for name in ("left_cheek", "right_cheek"):
                out[name] = RoiSample(np.full(3, np.nan), 0, 0.1, False)
        return out, np.empty((0, 3), np.uint8)

    return measure


def run(hr, occlude_cheeks=False, **synthetic):
    pipe = Pipeline(CFG, face=StandInFace(), roi_fn=patch_rois(occlude_cheeks))
    frames = synthetic_frames(hr_bpm=hr, seconds=20, width=W, height=H, **synthetic)
    return process_video(None, CFG, pipeline=pipe, frames=frames)


@pytest.mark.parametrize("hr", [58.0, 75.0, 110.0])
def test_known_hr_within_1_bpm(hr):
    res = run(hr)
    assert abs(res.hr_median_bpm - hr) < 1.0
    assert abs(res.hr_whole_bpm - hr) < 1.0
    assert abs(res.hr_last_window_bpm - hr) < 1.0
    assert res.records[0].hr_bpm is None and res.records[0].flags == ["NO_SIGNAL"]  # warm-up
    assert sum(r.hr_bpm is not None for r in res.records) >= 9  # one per second after 10 s


def test_dropped_frames_jitter_and_noise():
    res = run(84.0, drop_probability=0.15, jitter_sec=0.004, noise_std=4.0)
    assert abs(res.hr_median_bpm - 84.0) < 1.0


def test_masked_cheeks_flagged_and_hr_from_forehead():
    res = run(70.0, occlude_cheeks=True)
    with_hr = [r for r in res.records if r.hr_bpm is not None]
    assert with_hr and all("MASKED_PARTIAL" in r.flags and r.rois == "F" for r in with_hr)
    assert abs(res.hr_median_bpm - 70.0) < 1.0


def test_records_always_have_flags():
    with pytest.raises(ValueError):
        HrRecord(1.0, 72.0, 0.8, [])
    with pytest.raises(ValueError):
        HrRecord(1.0, None, 0.0, ["OK"])


@pytest.mark.skipif(not os.environ.get("FACEVITALS_TEST_FACE"), reason="set FACEVITALS_TEST_FACE")
def test_real_models_on_face_photo():
    frames = synthetic_frames(hr_bpm=66.0, seconds=20, width=640, height=480,
                              face_image=os.environ["FACEVITALS_TEST_FACE"])  # fmt: skip
    res = process_video(None, CFG, frames=frames)
    assert abs(res.hr_median_bpm - 66.0) < 1.0 and res.locked_fraction > 0.9
