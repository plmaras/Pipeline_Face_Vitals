"""PipelineCore: the causal, step-based processing core.

Stage: runtime (drives stages 1-9). Requirements: R1 (offline and online).

    core = PipelineCore(cfg)
    for frame in source:
        for record in core.push_frame(frame):
            sink.write(record)

Per frame (stages 1-4): quality -> subject manager -> landmarks -> ROIs -> buffer.
Every ``hop_sec`` (stages 5-9): build window -> analyse -> output record.

Design rules:
    * No threads inside (design principle 7). Online threading (pass 5) wraps this.
    * The core never drops frames; every pushed frame is processed.
    * BUFFER_RESET events from stage 2 clear the trace buffer and the HR
      estimator immediately (hard rule 3).
    * A record is emitted at every hop, even without a target or signal, so
      the consumer always knows the status (design principle 2).

Components can be injected (tests, or reusing loaded models across recordings).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from facevitals.core.config import FaceVitalsConfig
from facevitals.core.log import get_logger
from facevitals.core.registry import LANDMARKERS
from facevitals.core.types import (
    Frame,
    FrameQuality,
    LockState,
    OutputRecord,
    StatusFlag,
    SubjectEvent,
    SubjectState,
)
from facevitals.debug.dump import DebugDumper
from facevitals.geometry.landmarkers.base import Landmarker
from facevitals.quality.frame_quality import assess_frame
from facevitals.regions.region_analyzer import RegionAnalyzer, RegionResult
from facevitals.regions.roi_definitions import ROI_SHORT_NAMES
from facevitals.runtime.analysis import COMBINED_ROI, WindowAnalysis, WindowAnalyzer
from facevitals.signals.buffers import TraceBuffer
from facevitals.signals.traces import build_window
from facevitals.subject.subject_manager import SubjectManager
from facevitals.supervisor.status import window_flags

_log = get_logger("runtime")


@dataclass(frozen=True, eq=False)
class FrameResult:
    """Everything known about one frame (for overlays and per-frame dumps)."""

    frame_index: int
    t_sec: float
    quality: FrameQuality
    subject: SubjectState
    regions: RegionResult


@dataclass(frozen=True, eq=False)
class WindowResult:
    record: OutputRecord
    analysis: WindowAnalysis | None  # None when no window was analysed (no target / warm-up)


@dataclass
class PipelineComponents:
    """Loaded models and stateful parts. Pass to reuse models across recordings."""

    subject: SubjectManager
    landmarker: Landmarker
    regions: RegionAnalyzer
    analyzer: WindowAnalyzer

    @classmethod
    def build(cls, cfg: FaceVitalsConfig) -> PipelineComponents:
        lm = cfg.geometry.landmarker
        return cls(
            SubjectManager(cfg.subject),
            LANDMARKERS.create(lm.name, **lm.params),
            RegionAnalyzer(cfg.regions),
            WindowAnalyzer(cfg),
        )

    def reset(self) -> None:
        """Clear all per-recording state; loaded models stay in memory."""
        self.subject.reset()
        self.analyzer.hr_estimator.reset()


@dataclass
class _EmitClock:
    next_t: float | None = None


class PipelineCore:
    def __init__(
        self,
        cfg: FaceVitalsConfig,
        components: PipelineComponents | None = None,
        dumper: DebugDumper | None = None,
        keep_all_samples: bool = False,
    ) -> None:
        """Args:
        keep_all_samples: keep every trace sample (offline whole-clip analysis);
            otherwise only the last window (+ margin) is kept (online).
        """
        self.cfg = cfg
        self.c = components or PipelineComponents.build(cfg)
        self.dumper = dumper or DebugDumper(None)
        max_age = None if keep_all_samples else cfg.signals.window_sec + 2 * cfg.signals.max_gap_sec
        self.buffer = TraceBuffer(max_age)
        self.last_frame: FrameResult | None = None
        self.window_results: list[WindowResult] = []
        self.ita_samples: list[float] = []
        self._clock = _EmitClock()
        self._n_windows = 0

    # ------------------------------------------------------------------ per frame
    def push_frame(self, frame: Frame) -> list[OutputRecord]:
        quality = assess_frame(frame)
        subject = self.c.subject.step(frame)
        if SubjectEvent.BUFFER_RESET in subject.events:
            self.buffer.reset()
            self.c.analyzer.hr_estimator.reset()
            _log.info(
                "Buffers reset at t=%.2f s (%s)", frame.t_sec, [e.value for e in subject.events]
            )
        regions = RegionResult([])
        if subject.state == LockState.LOCKED and subject.bbox_xyxy is not None:
            geometry = self.c.landmarker.landmarks(frame.image_bgr, subject.bbox_xyxy)
            regions = self.c.regions.analyze(frame, geometry, self._want_ita(frame, quality))
            self.buffer.push(frame.t_sec, regions.measurements)
            if regions.ita_deg is not None:
                self.ita_samples.append(regions.ita_deg)
        self.last_frame = FrameResult(frame.index, frame.t_sec, quality, subject, regions)
        return self._maybe_emit(frame.t_sec, subject)

    def _want_ita(self, frame: Frame, quality: FrameQuality) -> bool:
        lo, hi = self.cfg.regions.ita_luminance_range
        n = self.cfg.regions.ita_every_n_frames
        return n > 0 and frame.index % n == 0 and lo <= quality.luminance <= hi

    # ------------------------------------------------------------------ per window
    def _maybe_emit(self, t_sec: float, subject: SubjectState) -> list[OutputRecord]:
        hop = self.cfg.signals.hop_sec
        if self._clock.next_t is None:
            self._clock.next_t = t_sec + hop
        if t_sec < self._clock.next_t:
            return []
        # Skip missed hops after a long frame gap instead of emitting a burst.
        while self._clock.next_t <= t_sec:
            self._clock.next_t += hop
        result = self._window_result(t_sec, subject)
        self.window_results.append(result)
        return [result.record]

    def _window_result(self, t_sec: float, subject: SubjectState) -> WindowResult:
        if subject.state != LockState.LOCKED:
            return WindowResult(
                OutputRecord(t_sec, None, None, 0.0, (StatusFlag.TARGET_LOST,)), None
            )
        t_first = self.buffer.t_first
        if t_first is None or t_sec - t_first < self.cfg.signals.window_sec:
            rec = OutputRecord(t_sec, subject.track_id, None, 0.0, (StatusFlag.NO_SIGNAL,))
            return WindowResult(rec, None)  # warm-up: window not full yet
        analysis = self.analyze_window(t_sec)
        return WindowResult(self._record(t_sec, subject.track_id, analysis), analysis)

    def analyze_window(
        self, t_end_sec: float, window_sec: float | None = None, label: str | None = None
    ) -> WindowAnalysis:
        """Stages 5-8 on the window ending at ``t_end_sec`` (public for offline use).

        ``label`` names the dump (e.g. "whole_clip"); default is a running window number.
        """
        build = build_window(self.buffer, t_end_sec, self.cfg.signals, window_sec)
        analysis = self.c.analyzer.analyze(build)
        self._dump_window(t_end_sec, analysis, label)
        return analysis

    def _record(self, t_sec: float, track_id: int | None, a: WindowAnalysis) -> OutputRecord:
        hr_ok = a.hr.hr_bpm is not None
        flags = window_flags(
            hr_ok, a.kept_rois, self.cfg.status.lower_face_rois, self.cfg.regions.rois
        )
        return OutputRecord(
            t_sec,
            track_id,
            a.hr.hr_bpm,
            a.hr.confidence if hr_ok else 0.0,
            flags,
            contributing_rois(a, self.cfg.regions.rois),
        )

    def _dump_window(self, t_end_sec: float, a: WindowAnalysis, label: str | None) -> None:
        if not self.dumper.enabled:
            return
        key = label or f"w{self._n_windows:05d}"
        self._n_windows += label is None
        arrays = {"t_sec": a.build.window.t_sec, "gaps_mask": a.build.window.gaps_mask}
        arrays |= {f"raw__{k}": v for k, v in a.build.window.traces.items()}
        arrays |= {f"cond__{k}": v for k, v in a.conditioned.items()}
        arrays |= {f"cand__{c.source}__{c.roi}": c.signal for c in a.candidates}
        if a.fused is not None:
            arrays |= {"fused": a.fused, "freqs_hz": a.freqs_hz, "power": a.power}
        self.dumper.arrays("signals", key, **arrays)
        self.dumper.summary("pulse", {
            "window": key, "t_end_sec": t_end_sec,
            "hr_bpm": a.hr.hr_bpm, "confidence": a.hr.confidence, "fused_snr_db": a.fused_snr_db,
            "dropped_rois": a.build.dropped, "valid_fraction": a.build.valid_fraction,
            "candidates": [
                {"source": c.source, "roi": c.roi,
                 "snr_db": round(c.snr_db, 2), "weight": round(c.weight, 3)}
                for c in a.candidates
            ],
        })  # fmt: skip


def contributing_rois(a: WindowAnalysis, roi_order: tuple[str, ...]) -> str:
    """Compact ROI list, e.g. "F+LC+RC": ROIs with a non-zero fusion weight."""
    used = {c.roi for c in a.candidates if c.weight > 0}
    if COMBINED_ROI in used:
        used |= a.kept_rois
    return "+".join(ROI_SHORT_NAMES.get(r, r) for r in roi_order if r in used)


def median_or_none(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None
