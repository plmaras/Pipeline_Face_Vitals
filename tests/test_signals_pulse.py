"""signals.py and pulse.py on synthetic signals with a known heart rate."""

import numpy as np
import pytest

from facevitals.config import load_config
from facevitals.pulse import METHODS, estimate_hr, peak_hz, snr_db, spectrum
from facevitals.roi import RoiSample
from facevitals.signals import TraceBuffer, bandpass, ratio_detrend, resample

FS = 30.0
CFG = load_config()


def relative_rgb(hr_bpm, seconds=10, noise=0.001, brightness_noise=0.0, seed=0):
    """(T, 3) relative colour changes: pulse in the skin's colour direction + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    x = 0.005 * np.sin(2 * np.pi * hr_bpm / 60 * t)[:, None] * np.array([0.43, 1.0, 0.69])
    x += noise * rng.standard_normal(x.shape)
    x += brightness_noise * np.convolve(rng.standard_normal(t.size), np.ones(15) / 15, "same")[:, None]
    return bandpass(x, FS)


def hr_of(x):
    f, p = spectrum(x, FS, CFG.pulse)
    return 60 * peak_hz(f, p, (0.7, 3.5))


@pytest.mark.parametrize("method", ["green", "chrom", "pos"])
@pytest.mark.parametrize("hr", [55.0, 80.0, 130.0])
def test_methods_recover_hr(method, hr):
    assert abs(hr_of(METHODS[method](relative_rgb(hr), FS)) - hr) < 1.0


@pytest.mark.parametrize("method", ["chrom", "pos"])
def test_chrom_pos_ignore_brightness_changes(method):
    # brightness noise 4x larger than the pulse: GREEN fails here, CHROM/POS should not
    rgb = relative_rgb(72.0, brightness_noise=0.02, seed=3)
    assert abs(hr_of(METHODS[method](rgb, FS)) - 72.0) < 1.5


def test_peak_is_refined_between_bins():
    t = np.arange(0, 10, 1 / FS)
    cfg = load_config(overrides={"pulse": {"welch_segment_sec": 10.0, "nfft": 256}}).pulse
    for f_true in (1.013, 1.27, 2.031):
        f, p = spectrum(np.sin(2 * np.pi * f_true * t), FS, cfg)
        assert abs(peak_hz(f, p, (0.7, 3.5)) - f_true) < 0.01  # bins are 0.117 Hz apart


def test_snr_high_for_pulse_low_for_noise():
    rng = np.random.default_rng(0)
    t = np.arange(0, 10, 1 / FS)
    clean = np.sin(2 * np.pi * 1.2 * t) + 0.05 * rng.standard_normal(t.size)
    noise = bandpass(rng.standard_normal(t.size), FS)
    assert snr_db(*spectrum(clean, FS, CFG.pulse), (0.7, 3.5), 0.1) > 5
    assert snr_db(*spectrum(noise, FS, CFG.pulse), (0.7, 3.5), 0.1) < 0


def test_estimate_hr_and_no_signal():
    traces = {"forehead": relative_rgb(66.0), "left_cheek": relative_rgb(66.0, seed=1)}
    res = estimate_hr(traces, {"forehead": 500, "left_cheek": 300}, CFG.pulse, FS, (0.7, 3.5))
    assert abs(res.hr_bpm - 66.0) < 1.0 and 0 < res.confidence <= 1
    assert abs(sum(c["weight"] for c in res.candidates) - 1) < 1e-9
    noise = {"forehead": bandpass(np.random.default_rng(5).standard_normal((300, 3)), FS)}
    assert estimate_hr(noise, {"forehead": 1}, CFG.pulse, FS, (0.7, 3.5)).hr_bpm is None


def test_ratio_detrend_removes_drift_keeps_pulse():
    t = np.arange(0, 10, 1 / FS)
    pulse = 0.005 * np.sin(2 * np.pi * 1.2 * t)
    x = (150 * (1 + 0.01 * t) * (1 + pulse))[:, None]  # 10 % brightness drift
    rel = ratio_detrend(x, FS, 0.3)[30:-30, 0]
    assert np.corrcoef(rel, pulse[30:-30])[0, 1] > 0.99


def test_resample_fills_short_gaps_rejects_long_ones():
    t = np.arange(0, 3, 1 / FS)
    grid = np.arange(0.2, 2.9, 1 / FS)
    keep = np.ones(t.size, bool)
    keep[40:44] = False  # 0.17 s gap: filled
    values, _ = resample(t[keep], 2 * t[keep, None], grid, max_gap_sec=0.5)
    np.testing.assert_allclose(values[:, 0], 2 * grid)
    keep[30:60] = False  # 1 s gap: rejected
    values, reason = resample(t[keep], t[keep, None], grid, max_gap_sec=0.5)
    assert values is None and "gap" in reason


def test_buffer_drops_often_invalid_roi():
    buf = TraceBuffer()
    for k in range(400):
        ok = RoiSample(np.array([150.0, 100.0, 80.0]), 100, 1.0, True)
        bad = RoiSample(np.full(3, np.nan), 0, 0.1, False)
        buf.add(k / FS, {"forehead": ok, "left_cheek": bad})
    win = buf.window(13.0, 10.0, CFG.signals)
    assert list(win.traces) == ["forehead"] and "left_cheek" in win.dropped
