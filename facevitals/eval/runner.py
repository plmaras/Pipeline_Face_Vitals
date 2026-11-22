"""Evaluation runner: pipeline over every recording of a dataset -> rows for the report.

Stage: eval (R2).

Waveform mode (per window):
    1. Run OfflineRunner on the recording.
    2. Stitch the fused pulse and estimate ONE time offset vs the reference (PPG).
    3. Detect reference beats once; reference HR per prediction window.
    -> one row per output record whose window lies fully inside the video.

Scalar mode (per recording):
    -> one row per recording with estimates (a) median window HR,
       (b) whole-clip Welch HR, (c) final-window HR, plus ITA.

Failures (missing video, decode error, ...) are recorded with the reason and
appear in the report. Nothing is skipped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from facevitals.core.config import FaceVitalsConfig
from facevitals.core.log import get_logger
from facevitals.eval.config import EvalConfig
from facevitals.eval.datasets.base import (
    DatasetLoader,
    Recording,
    ReferenceScalar,
    ReferenceWaveform,
)
from facevitals.eval.reference import detect_beats, window_reference_hr
from facevitals.eval.sync import estimate_offset, stitch_pulse
from facevitals.regions.ita import ita_stratum
from facevitals.runtime.offline import OfflineResult, OfflineRunner

_log = get_logger("eval")


@dataclass
class DatasetResults:
    name: str
    mode: str
    rows: list[dict[str, Any]] = field(default_factory=list)  # windows or recordings
    status: list[dict[str, Any]] = field(default_factory=list)  # one per recording


def evaluate_dataset(
    loader: DatasetLoader, runner: OfflineRunner, cfg: FaceVitalsConfig, ecfg: EvalConfig
) -> DatasetResults:
    recs = loader.recordings()
    if ecfg.max_recordings is not None:
        recs = recs[: ecfg.max_recordings]
    out = DatasetResults(loader.name, loader.reference_mode)
    for i, rec in enumerate(recs, 1):
        status = {"rec_id": rec.rec_id, "subject_id": rec.subject_id, "status": "ok", "reason": ""}
        if rec.open_source is None:
            status.update(status="missing_video", reason="no video file found")
            out.status.append(status)
            continue
        _log.info("[%s %d/%d] %s", loader.name, i, len(recs), rec.rec_id)
        try:
            with rec.open_source() as source:
                result = runner.run(source)
            ref = rec.load_reference()
            if isinstance(ref, ReferenceWaveform):
                rows, extra = waveform_rows(rec, result, ref, cfg, ecfg)
            else:
                rows, extra = [scalar_row(rec, result, ref)], {}
            out.rows.extend(rows)
            status.update(extra)
        except Exception as exc:  # noqa: BLE001 - logged and reported per recording
            _log.exception("Recording %s failed", rec.rec_id)
            status.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        out.status.append(status)
    if out.mode == "scalar":
        assign_subject_ita(out.rows, ecfg)
    return out


def waveform_rows(
    rec: Recording,
    result: OfflineResult,
    ref: ReferenceWaveform,
    cfg: FaceVitalsConfig,
    ecfg: EvalConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fs = cfg.signals.fs_hz
    pulses = [(w.analysis.build.window.t_sec, w.analysis.fused) for w in result.windows
              if w.analysis is not None and w.analysis.fused is not None]  # fmt: skip
    offset, corr = 0.0, float("nan")
    if ref.kind == "PPG" and pulses:
        t_p, p = stitch_pulse(pulses, fs)
        offset, corr = estimate_offset(t_p, p, ref, fs, ecfg.sync_max_lag_sec)
    elif ref.kind == "ECG":
        _log.warning("%s: ECG reference, no cross-correlation sync (offset 0)", rec.rec_id)
    beats = detect_beats(ref, ecfg.beats)
    t_video0 = float(result.frame_t_sec[0]) if result.frame_t_sec.size else 0.0
    win = cfg.signals.window_sec
    rows = []
    for rec_out in result.records:
        t0 = rec_out.t_sec - win
        hr_ref = window_reference_hr(beats, t0 + offset, rec_out.t_sec + offset, ecfg.beats)
        if t0 < t_video0:
            continue  # window not fully inside the video
        rows.append({
            "rec_id": rec.rec_id, "subject_id": rec.subject_id, **_meta(rec),
            "t_end_sec": rec_out.t_sec, "hr_pred_bpm": rec_out.hr_bpm,
            "confidence": rec_out.confidence, "flags": "+".join(f.value for f in rec_out.flags),
            "rois": rec_out.rois,
            "hr_ref_bpm": hr_ref,
            "ita_deg": result.ita_deg,
            "ita_stratum": ita_stratum(result.ita_deg, ecfg.ita_thresholds_deg)
            if result.ita_deg is not None else "unknown",
        })  # fmt: skip
    return rows, {"sync_offset_sec": offset, "sync_corr": corr, "n_beats": int(beats.size)}


def scalar_row(rec: Recording, result: OfflineResult, ref: ReferenceScalar) -> dict[str, Any]:
    whole, final = result.whole_clip, result.final_window
    duration = (
        float(result.frame_t_sec[-1] - result.frame_t_sec[0]) if result.frame_t_sec.size else 0.0
    )
    return {
        "rec_id": rec.rec_id, "subject_id": rec.subject_id, **_meta(rec),
        "hr_ref_bpm": ref.hr_bpm,
        "est_a_median_bpm": result.hr_median_bpm,
        "est_b_whole_clip_bpm": whole.hr.hr_bpm if whole else None,
        "est_c_final_window_bpm": final.hr.hr_bpm if final else None,
        "conf_b": whole.hr.confidence if whole else 0.0,
        "n_windows": len(result.windows), "n_windows_with_hr": int(result.window_hrs_bpm.size),
        "duration_sec": duration, "locked_fraction": float(result.frame_locked.mean()),
        "mean_luminance": float(result.frame_luminance.mean()), "ita_deg": result.ita_deg,
    }  # fmt: skip


def assign_subject_ita(rows: list[dict[str, Any]], ecfg: EvalConfig) -> None:
    """Subject-level ITA from well-lit recordings, carried to all of the subject's
    recordings (ITA caveat, Section 6.4: never stratify by ITA from dark frames)."""
    by_subject: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_subject.setdefault(r["subject_id"], []).append(r)
    for recs in by_subject.values():
        lit = [
            r["ita_deg"]
            for r in recs
            if r["ita_deg"] is not None
            and r.get("lighting", "unspecified") in ecfg.ita_well_lit_labels
        ]
        any_ita = [r["ita_deg"] for r in recs if r["ita_deg"] is not None]
        values, source = (lit, "well_lit") if lit else (any_ita, "any_lighting")
        ita = float(np.median(values)) if values else None
        for r in recs:
            r["subject_ita_deg"] = ita
            r["subject_ita_source"] = source if values else "none"
            r["ita_stratum"] = (
                ita_stratum(ita, ecfg.ita_thresholds_deg) if ita is not None else "unknown"
            )


def _meta(rec: Recording) -> dict[str, Any]:
    """Subgroup columns only: no vitals or free text in report rows."""
    skip = {"spo2", "bp_sys", "bp_dia", "temp_f", "height_cm", "weight_kg", "age"}
    return {k: v for k, v in rec.metadata.items() if k not in skip}
