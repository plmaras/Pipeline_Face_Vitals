"""Stages 7-8: classical extractors, SNR, fusion, spectrum, confidence."""

from __future__ import annotations

import numpy as np
import pytest

from facevitals.core.types import PulseCandidate
from facevitals.hr.confidence import hr_confidence
from facevitals.hr.spectrum import peak_in_band, welch_spectrum
from facevitals.pulse.classical.chrom import ChromExtractor
from facevitals.pulse.classical.green import GreenExtractor
from facevitals.pulse.classical.pos import PosExtractor
from facevitals.pulse.fusion import fuse
from facevitals.pulse.snr import spectral_snr_db
from facevitals.signals.bandpass import bandpass
from tests.helpers import relative_rgb

FS = 30.0


def hr_of(x: np.ndarray) -> float:
    f, p = welch_spectrum(x, FS, 8.0, 0.75, 4096)
    return 60 * peak_in_band(f, p, (0.7, 3.5))[0]


@pytest.mark.parametrize("extractor", [GreenExtractor(), ChromExtractor(), PosExtractor()])
@pytest.mark.parametrize("hr_bpm", [55.0, 80.0, 130.0])
def test_extractors_recover_hr(extractor, hr_bpm: float) -> None:
    rel = bandpass(relative_rgb(hr_bpm, FS, 10, noise=0.001), FS)
    assert abs(hr_of(extractor.extract(rel, FS)) - hr_bpm) < 1.0


@pytest.mark.parametrize("extractor", [ChromExtractor(), PosExtractor()])
def test_chrom_pos_reject_common_intensity_changes(extractor) -> None:
    # Brightness noise 4x the pulse: GREEN fails, chrominance methods do not.
    rel = bandpass(relative_rgb(72.0, FS, 10, intensity_noise=0.02, seed=3), FS)
    assert abs(hr_of(extractor.extract(rel, FS)) - 72.0) < 1.5


def test_parabolic_interpolation_is_sub_bin() -> None:
    t = np.arange(0, 10, 1 / FS)
    for f_true in (1.013, 1.27, 2.031):
        f, p = welch_spectrum(np.sin(2 * np.pi * f_true * t), FS, 10.0, 0.5, 256)
        assert abs(peak_in_band(f, p, (0.7, 3.5))[0] - f_true) < 0.01  # bins are 0.117 Hz apart


def test_snr_high_for_pulse_low_for_noise() -> None:
    t = np.arange(0, 10, 1 / FS)
    rng = np.random.default_rng(0)
    clean = np.sin(2 * np.pi * 1.2 * t) + 0.05 * rng.standard_normal(t.size)
    noise = bandpass(rng.standard_normal(t.size), FS)
    snr_clean, peak = spectral_snr_db(*welch_spectrum(clean, FS, 8, 0.75, 4096), (0.7, 3.5), 0.1)
    snr_noise, _ = spectral_snr_db(*welch_spectrum(noise, FS, 8, 0.75, 4096), (0.7, 3.5), 0.1)
    assert snr_clean > 5 and snr_noise < 0 and abs(peak - 1.2) < 0.02


def _cand(signal, snr, roi="forehead") -> PulseCandidate:
    return PulseCandidate(signal.astype(np.float32), FS, "pos", roi, snr, 0.0)


def test_fusion_aligns_signs_and_weights_by_snr() -> None:
    t = np.arange(0, 10, 1 / FS)
    s = np.sin(2 * np.pi * 1.2 * t)
    fused, scored = fuse([_cand(s, 6.0), _cand(-s, 3.0), _cand(s, -2.0)], floor_db=0.0)
    assert np.corrcoef(fused, s)[0, 1] > 0.999  # the inverted candidate did not cancel
    assert [round(c.weight, 3) for c in scored] == [round(6 / 9, 3), round(3 / 9, 3), 0.0]


def test_fusion_returns_none_without_signal() -> None:
    t = np.arange(0, 10, 1 / FS)
    fused, scored = fuse([_cand(np.sin(t), -3.0), _cand(np.cos(t), -1.0)], floor_db=0.0)
    assert fused is None and all(c.weight == 0 for c in scored)


def test_confidence_monotonic() -> None:
    c = [hr_confidence(s, 3, 3.0, 2.0, 3) for s in (-5, 0, 3, 6, 12)]
    assert c == sorted(c) and abs(c[2] - 0.5) < 1e-9
    assert hr_confidence(6, 1, 3.0, 2.0, 3) < hr_confidence(6, 3, 3.0, 2.0, 3)
