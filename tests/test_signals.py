"""Stage 5-6: resampling with gaps, buffers, detrending, band-pass, conditioner."""

from __future__ import annotations

import numpy as np
import pytest

from facevitals.core.config import PluginConfig
from facevitals.core.types import RoiMeasurement
from facevitals.signals.bandpass import bandpass
from facevitals.signals.buffers import TraceBuffer
from facevitals.signals.conditioner import Conditioner
from facevitals.signals.detrend import ratio_detrend, smoothness_priors_lambda
from facevitals.signals.resample import resample_to_grid, uniform_grid


def test_uniform_grid_ends_at_t_end() -> None:
    g = uniform_grid(10.0, 2.0, 30.0)
    assert g.size == 60 and g[-1] == 10.0 and np.allclose(np.diff(g), 1 / 30)


def test_resample_marks_short_gap_and_rejects_long_gap() -> None:
    t = np.arange(0, 3, 1 / 30)
    v = np.column_stack([t, 2 * t])
    valid = np.ones(t.size, bool)
    valid[40:44] = False  # 5 missing frames = 0.167 s
    grid = uniform_grid(2.9, 2.5, 30.0)
    res = resample_to_grid(t, v, valid, grid, gap_mark_sec=0.1, max_gap_sec=0.5)
    assert res.ok and res.gap_mask.any()
    np.testing.assert_allclose(res.values[:, 1], 2 * grid, atol=1e-9)  # linear data is exact
    valid[30:60] = False  # 1 s gap
    assert not resample_to_grid(t, v, valid, grid, 0.1, 0.5).ok


def test_resample_does_not_extrapolate() -> None:
    t = np.arange(1.0, 3.0, 1 / 30)
    res = resample_to_grid(
        t, t[:, None], np.ones(t.size, bool), uniform_grid(2.9, 2.5, 30), 0.1, 0.5
    )
    assert not res.ok and "cover" in res.reason


def test_buffer_reset_and_truncate() -> None:
    buf = TraceBuffer(max_age_sec=1.0)
    m = [RoiMeasurement("forehead", np.ones(3), 10, 1.0, True)]
    for k in range(90):
        buf.push(k / 30, m)
    assert buf.t_first >= 89 / 30 - 1.0 - 1e-9  # old samples dropped
    buf.truncate_after(2.5)
    assert buf.series("forehead", 0, 10).t_sec.max() <= 2.5
    buf.reset()
    assert len(buf) == 0
    with pytest.raises(ValueError):
        buf.push(1.0, m)
        buf.push(1.0, m)


def test_lambda_formula_gives_requested_cutoff() -> None:
    fs, fc = 30.0, 0.3
    lam = smoothness_priors_lambda(fc, fs)
    w = 2 * np.pi * fc / fs
    d2 = (2 - 2 * np.cos(w)) ** 2
    assert abs(lam**2 * d2 / (1 + lam**2 * d2) - 0.5) < 1e-9


def test_ratio_detrend_removes_drift_keeps_pulse() -> None:
    fs = 30.0
    t = np.arange(0, 10, 1 / fs)
    pulse = 0.005 * np.sin(2 * np.pi * 1.2 * t)
    drift = 1 + 0.1 * t / 10  # 10 % brightness ramp
    x = (150 * drift * (1 + pulse))[:, None]
    rel = ratio_detrend(x, fs, trend_cutoff_hz=0.3)[:, 0]
    mid = slice(30, -30)  # ignore edges
    assert np.corrcoef(rel[mid], pulse[mid])[0, 1] > 0.99
    assert abs(rel[mid].std() / pulse[mid].std() - 1) < 0.1


def test_bandpass_rejects_out_of_band() -> None:
    fs = 30.0
    t = np.arange(0, 20, 1 / fs)
    x = np.sin(2 * np.pi * 1.5 * t) + np.sin(2 * np.pi * 0.1 * t) + np.sin(2 * np.pi * 8 * t)
    y = bandpass(x, fs, 0.7, 3.5)
    target = np.sin(2 * np.pi * 1.5 * t)
    assert np.abs(y[60:-60] - target[60:-60]).max() < 0.05


def test_conditioner_validates_params_at_startup() -> None:
    with pytest.raises(TypeError):
        Conditioner([PluginConfig("bandpass", {"low": 0.7})])
    with pytest.raises(ValueError, match="Unknown"):
        Conditioner([PluginConfig("nlms", {})])
