"""The synthetic generator really contains the HR it claims (sanity-check level)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from facevitals.debug.synthetic import (
    dominant_hr_bpm,
    generate,
    patch_green_trace,
    pulse_waveform,
    resample_uniform,
)


def _measure(cfg) -> float:
    samples = list(generate(cfg))
    t = np.array([s.frame.t_sec for s in samples])
    boxes = np.array([s.patch_xyxy for s in samples])
    green = patch_green_trace([s.frame.image_bgr for s in samples], boxes)
    return dominant_hr_bpm(resample_uniform(t, green, cfg.fps), cfg.fps)


@pytest.mark.parametrize("hr_bpm", [48.0, 72.0, 120.0, 180.0])
def test_known_hr_is_recovered(small_synth_cfg, hr_bpm: float) -> None:
    cfg = dataclasses.replace(small_synth_cfg, hr_bpm=hr_bpm)
    assert abs(_measure(cfg) - hr_bpm) < 1.0


def test_known_hr_survives_drops_jitter_and_jpeg(small_synth_cfg) -> None:
    cfg = dataclasses.replace(
        small_synth_cfg, drop_probability=0.1, timestamp_jitter_sec=0.002, jpeg_quality=80
    )
    assert abs(_measure(cfg) - cfg.hr_bpm) < 1.0


def test_generation_is_deterministic(small_synth_cfg) -> None:
    a = next(generate(small_synth_cfg)).frame.image_bgr
    b = next(generate(small_synth_cfg)).frame.image_bgr
    assert np.array_equal(a, b)


def test_pulse_waveform_frequency() -> None:
    t = np.arange(0, 30, 1 / 30)
    assert abs(dominant_hr_bpm(pulse_waveform(t, 66.0, 0.25), 30.0) - 66.0) < 0.5
