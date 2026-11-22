"""Video sources: real timestamps, no dropped frames, luminance."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from facevitals.debug.synthetic import SyntheticVideoSource, write_synthetic_clip
from facevitals.io.sources import VideoFileSource
from facevitals.quality.frame_quality import mean_luminance


def test_file_source_reads_every_frame_with_container_timestamps(
    tmp_path: Path, small_synth_cfg
) -> None:
    clip = tmp_path / "clip.avi"
    gt = np.load(write_synthetic_clip(small_synth_cfg, clip))
    with VideoFileSource(clip) as src:
        frames = list(src)
    t = np.array([f.t_sec for f in frames])
    assert len(frames) == len(gt["t_sec"])  # never drops frames
    assert [f.index for f in frames] == list(range(len(frames)))
    assert t[0] == 0.0 and np.all(np.diff(t) > 0)
    np.testing.assert_allclose(np.diff(t), 1 / small_synth_cfg.fps, atol=1e-6)


def test_synthetic_source_keeps_real_timestamps_with_drops(small_synth_cfg) -> None:
    cfg = dataclasses.replace(small_synth_cfg, drop_probability=0.2, timestamp_jitter_sec=0.003)
    t = np.array([f.t_sec for f in SyntheticVideoSource(cfg)])
    nominal = int(cfg.duration_sec * cfg.fps)
    assert len(t) < nominal  # some frames were dropped
    assert np.all(np.diff(t) > 0)
    assert np.diff(t).max() > 1.5 / cfg.fps  # gaps are visible in the timestamps


def test_mean_luminance_known_values() -> None:
    white = np.full((4, 4, 3), 255, np.uint8)
    assert abs(mean_luminance(white) - 255.0) < 1e-9
    green_bgr = np.zeros((4, 4, 3), np.uint8)
    green_bgr[..., 1] = 100
    assert abs(mean_luminance(green_bgr) - 58.7) < 1e-9
