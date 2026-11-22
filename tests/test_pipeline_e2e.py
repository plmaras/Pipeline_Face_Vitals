"""End-to-end: synthetic video -> PipelineCore / OfflineRunner -> HR within 1 BPM.

The patch tests use stub detector/landmarker/ROI stages (no models needed).
The face test runs the real models and needs a face image (never committed):
    FACEVITALS_TEST_FACE=/path/to/face.png pytest tests/test_pipeline_e2e.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from facevitals.core.config import load_config
from facevitals.core.plugins import load_plugins
from facevitals.core.types import StatusFlag
from facevitals.debug.synthetic import SyntheticVideoSource
from facevitals.runtime.offline import OfflineRunner
from tests.helpers import stub_components

REPO = Path(__file__).resolve().parents[1]


def _cfg(**synthetic):
    base = {"duration_sec": 20.0, "width": 96, "height": 72}
    return load_config(REPO / "configs/default.yaml", {"synthetic": {**base, **synthetic}})


@pytest.mark.parametrize("hr_bpm", [58.0, 75.0, 110.0])
def test_patch_pipeline_recovers_hr(hr_bpm: float) -> None:
    load_plugins()
    cfg = _cfg(hr_bpm=hr_bpm)
    res = OfflineRunner(cfg, stub_components(cfg)).run(SyntheticVideoSource(cfg.synthetic))
    hrs = res.window_hrs_bpm
    assert hrs.size >= 9  # one per second once the 10 s window is full
    assert abs(res.hr_median_bpm - hr_bpm) < 1.0
    assert abs(res.whole_clip.hr.hr_bpm - hr_bpm) < 1.0
    assert abs(res.final_window.hr.hr_bpm - hr_bpm) < 1.0
    first = res.records[0]
    assert first.hr_bpm is None and StatusFlag.NO_SIGNAL in first.flags  # warm-up is explicit


def test_patch_pipeline_with_drops_jitter_and_noise() -> None:
    load_plugins()
    cfg = _cfg(hr_bpm=84.0, drop_probability=0.15, timestamp_jitter_sec=0.004, noise_std=4.0)
    res = OfflineRunner(cfg, stub_components(cfg)).run(SyntheticVideoSource(cfg.synthetic))
    assert abs(res.hr_median_bpm - 84.0) < 1.0


def test_occluded_cheeks_set_masked_partial_and_hr_comes_from_forehead() -> None:
    load_plugins()
    cfg = _cfg(hr_bpm=70.0)
    comps = stub_components(cfg, occlude_cheeks=True)
    res = OfflineRunner(cfg, comps).run(SyntheticVideoSource(cfg.synthetic))
    with_hr = [r for r in res.records if r.hr_bpm is not None]
    assert with_hr and all(StatusFlag.MASKED_PARTIAL in r.flags for r in with_hr)
    assert all(r.rois == "F" for r in with_hr)
    assert abs(res.hr_median_bpm - 70.0) < 1.0


@pytest.mark.skipif(not os.environ.get("FACEVITALS_TEST_FACE"), reason="set FACEVITALS_TEST_FACE")
def test_face_pipeline_with_real_models() -> None:
    load_plugins()
    cfg = load_config(REPO / "configs/default.yaml", {"synthetic": {
        "face_image": os.environ["FACEVITALS_TEST_FACE"], "width": 640, "height": 480,
        "hr_bpm": 66.0, "duration_sec": 20.0}})  # fmt: skip
    res = OfflineRunner(cfg).run(SyntheticVideoSource(cfg.synthetic))
    assert abs(res.hr_median_bpm - 66.0) < 1.0
    assert res.frame_locked.mean() > 0.9
