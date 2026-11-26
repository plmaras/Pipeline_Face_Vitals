"""Pulse extraction (GREEN, CHROM, POS), quality scoring, fusion and heart rate.

    result = estimate_hr(conditioned_traces, pixel_counts, cfg)   # -> HrResult

Every method runs on every usable ROI (plus a "combined" ROI = pixel-weighted
average of all of them). Each candidate pulse is scored by its spectral SNR;
candidates are averaged with weights ~ max(SNR - floor, 0), after flipping
their sign to match the best one. HR = peak of the fused pulse's spectrum.
If no candidate has SNR above the floor, HR is None (NO_SIGNAL): we never
output a number we do not trust.

Input traces are RELATIVE colour changes (signals.condition): zero mean, RGB order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.signal import welch

from facevitals.signals import bandpass


# ---------------------------------------------------------------- methods
def green(rgb: np.ndarray, fs_hz: float) -> np.ndarray:
    """Green channel (Verkruysse et al. 2008). Blood absorbs green most, so more
    blood = less green: negate to get a pulse that rises with blood volume."""
    return -rgb[:, 1]


def chrom(rgb: np.ndarray, fs_hz: float) -> np.ndarray:
    """CHROM (de Haan & Jeanne 2013). Shine and brightness change R, G, B in the
    light's proportions; the pulse does not. Two colour-difference signals cancel
    the shine, and alpha cancels what is left: S = X - alpha*Y, alpha = std(X)/std(Y)."""
    x = 3 * rgb[:, 0] - 2 * rgb[:, 1]
    y = 1.5 * rgb[:, 0] + rgb[:, 1] - 1.5 * rgb[:, 2]
    return x - (x.std() / y.std() if y.std() > 0 else 0.0) * y


def pos(rgb: np.ndarray, fs_hz: float, subwindow_sec: float = 1.6) -> np.ndarray:
    """POS (Wang et al. 2017). Brightness changes move RGB along [1, 1, 1]; project
    onto the plane orthogonal to it (S1 = G - B, S2 = G + B - 2R) and combine:
    h = S1 + (std S1 / std S2) * S2. Done on 1.6 s sub-windows, overlap-added, so the
    combination can follow lighting changes."""
    n, win = len(rgb), max(2, int(round(subwindow_sec * fs_hz)))
    h = np.zeros(n)
    for start in range(max(1, n - win + 1)):
        c = rgb[start : start + win] - rgb[start : start + win].mean(axis=0)
        s1, s2 = c[:, 1] - c[:, 2], c[:, 1] + c[:, 2] - 2 * c[:, 0]
        seg = s1 + (s1.std() / s2.std() if s2.std() > 0 else 0.0) * s2
        h[start : start + win] += seg - seg.mean()
    return h


METHODS = {"green": green, "chrom": chrom, "pos": pos}


# ---------------------------------------------------------------- spectrum
def spectrum(x: np.ndarray, fs_hz: float, cfg: SimpleNamespace) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectrum: (freqs_hz, power)."""
    nper = min(len(x), int(round(cfg.welch_segment_sec * fs_hz)))
    return welch(x - x.mean(), fs_hz, "hann", nperseg=nper, noverlap=int(cfg.welch_overlap * nper),
                 nfft=max(cfg.nfft, nper), detrend=False)  # fmt: skip


def peak_hz(freqs: np.ndarray, power: np.ndarray, band_hz) -> float:
    """Highest peak in the band, refined between bins with a parabola through the
    log-power of the peak bin and its neighbours."""
    idx = np.flatnonzero((freqs >= band_hz[0]) & (freqs <= band_hz[1]))
    k = int(idx[np.argmax(power[idx])])
    if 0 < k < len(power) - 1:
        a, b, c = np.log(np.maximum(power[k - 1 : k + 2], 1e-30))
        if a - 2 * b + c < 0:
            return float(freqs[k] + 0.5 * (a - c) / (a - 2 * b + c) * (freqs[1] - freqs[0]))
    return float(freqs[k])


def snr_db(freqs: np.ndarray, power: np.ndarray, band_hz, delta_hz: float) -> float:
    """Power near the peak and its 2nd harmonic vs the rest of the band, in dB.
    Clean pulse -> high; noise -> about -8 dB with the default settings."""
    f0 = peak_hz(freqs, power, band_hz)
    in_band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    near = (abs(freqs - f0) <= delta_hz) | (abs(freqs - 2 * f0) <= delta_hz)
    signal, noise = power[in_band & near].sum(), power[in_band & ~near].sum()
    if signal <= 0:
        return -np.inf
    return float(10 * np.log10(signal / noise)) if noise > 0 else np.inf


# ---------------------------------------------------------------- fusion + HR
@dataclass
class HrResult:
    hr_bpm: float | None  # None = no reliable signal
    confidence: float  # 0-1
    snr_db: float | None = None
    rois_used: list[str] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)  # method, roi, snr_db, weight
    fused: np.ndarray | None = None
    signals: list[np.ndarray] = field(default_factory=list)  # each candidate's pulse (same order)


def estimate_hr(
    traces: dict[str, np.ndarray],
    pixels: dict[str, float],
    cfg: SimpleNamespace,
    fs_hz: float,
    band_hz,
    deep_pulses: dict[str, np.ndarray] | None = None,
) -> HrResult:
    """traces: {roi: (T, 3) conditioned RGB}; deep_pulses: {model name: (T,) pulse from the
    face crop}. Every classical method x ROI and every deep model is one candidate."""
    deep_pulses = deep_pulses or {}
    if not traces and not deep_pulses:
        return HrResult(None, 0.0)
    inputs = dict(traces)
    if cfg.combined_roi and len(traces) >= 2:
        w = np.array([pixels[r] for r in traces])
        inputs["combined"] = np.tensordot(w / w.sum(), np.stack(list(traces.values())), axes=1)

    raw_signals = [(method, roi, METHODS[method](rgb, fs_hz)) for roi, rgb in inputs.items()
                   for method in cfg.methods]  # fmt: skip
    raw_signals += [(name, "face", pulse) for name, pulse in deep_pulses.items()]
    signals, cands = [], []
    for method, roi, raw in raw_signals:
        s = bandpass(raw, fs_hz, band_hz)  # re-limit to the HR band
        signals.append((s - s.mean()) / (s.std() or 1.0))
        cands.append({"method": method, "roi": roi,
                      "snr_db": snr_db(*spectrum(s, fs_hz, cfg), band_hz, cfg.snr_delta_hz)})  # fmt: skip

    raw = np.array([max(c["snr_db"] - cfg.snr_floor_db, 0.0) for c in cands])
    raw[~np.isfinite(raw)] = 0.0
    if raw.sum() <= 0:
        for c in cands:
            c["weight"] = 0.0
        return HrResult(None, 0.0, candidates=cands, signals=signals)
    weights = raw / raw.sum()
    best = signals[int(np.argmax(weights))]
    fused = sum(w * (s if s @ best >= 0 else -s) for w, s in zip(weights, signals, strict=True))
    for c, w in zip(cands, weights, strict=True):
        c["weight"] = float(w)

    freqs, power = spectrum(fused, fs_hz, cfg)
    fused_snr = snr_db(freqs, power, band_hz, cfg.snr_delta_hz)
    used = {c["roi"] for c in cands if c["weight"] > 0}
    if "combined" in used:
        used |= set(traces)
    used.discard("combined")
    conf = confidence(fused_snr, len(traces) + ("face" in used), cfg)  # the deep crop counts as one region
    hr = 60.0 * peak_hz(freqs, power, band_hz)
    return HrResult(hr, conf, fused_snr, sorted(used), cands, fused, signals)


def confidence(snr: float, n_rois: int, cfg: SimpleNamespace) -> float:
    """sigmoid((SNR - mid) / scale) * min(1, n_rois / conf_rois_full): a clean pulse from
    several skin regions -> close to 1; noisy or few regions (mask, occlusion) -> lower."""
    snr_term = 1.0 / (1.0 + np.exp(-(min(snr, 1e3) - cfg.conf_snr_mid_db) / cfg.conf_snr_scale_db))
    return float(snr_term * min(1.0, n_rois / cfg.conf_rois_full))


# ---------------------------------------------------------------- plot
def plot_pulse(result: HrResult, fs_hz: float, cfg: SimpleNamespace, band_hz, path, title: str = ""):
    """Save a picture of one window: top = pulse waves over time, bottom = spectrum with the HR.

    Thin lines: the 3 candidates with the most weight. Thick line: the fused pulse.
    A good window shows waves that line up, and one clear peak in the spectrum.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    order = sorted(range(len(result.candidates)), key=lambda i: -result.candidates[i].get("weight", 0))[:3]
    if result.fused is not None:
        ref = result.fused
    elif result.signals:
        ref = result.signals[order[0]]
    else:
        ref = None
    t = np.arange(len(ref)) / fs_hz if ref is not None else []
    for i in order:
        c, sig = result.candidates[i], result.signals[i]
        sig = sig if ref is None or sig @ ref >= 0 else -sig  # same sign as the fused pulse
        ax1.plot(t, sig, lw=0.8, alpha=0.7, label=f"{c['method']} / {c['roi']}  SNR {c['snr_db']:.1f} dB")
    if result.fused is not None:
        fused = result.fused / (result.fused.std() or 1.0)
        ax1.plot(t, fused, "k", lw=2, label="fused")
        freqs, power = spectrum(fused, fs_hz, cfg)
        keep = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
        ax2.plot(60 * freqs[keep], power[keep] / power[keep].max(), "k")
        ax2.axvline(result.hr_bpm, color="r", ls="--", label=f"HR {result.hr_bpm:.1f} BPM")
        quality = f"SNR {result.snr_db:.1f} dB, confidence {result.confidence:.2f}"
        half = 60 * cfg.snr_delta_hz
        ax2.axvspan(result.hr_bpm - half, result.hr_bpm + half, color="r", alpha=0.15, label=quality)
        ax2.legend(loc="upper right")
    else:
        msg = "NO_SIGNAL: no candidate above the SNR floor"
        ax2.text(0.5, 0.5, msg, ha="center", transform=ax2.transAxes)
    ax1.set(xlabel="time in window (s)", ylabel="pulse (normalised)", title=title)
    ax1.legend(loc="upper right", fontsize=8)
    ax2.set(xlabel="heart rate (BPM)", ylabel="power (relative)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
