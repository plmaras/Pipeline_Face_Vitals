"""OfflineRunner: process a whole recording, then optional non-causal passes.

Stage: runtime. Requirement: R1 (offline inference on recorded video).

Runs ``PipelineCore`` over every frame (nothing is dropped, deterministic),
then computes the per-recording quantities that need the whole clip:

    (a) median of the sliding-window HRs           -> ``hr_median_bpm``
    (b) one Welch estimate over the whole clip     -> ``whole_clip``
    (c) the estimate from the final ``window_sec`` -> ``final_window``

(Section 6.2: we report all three and choose the primary metric later.)

Extension point: ``post_pass`` hook (pass 3: offline whole-video target
selection; pass 2: RTS smoother) receives the finished ``OfflineResult``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from facevitals.core.config import FaceVitalsConfig
from facevitals.core.log import get_logger
from facevitals.core.types import LockState, OutputRecord
from facevitals.debug.dump import DebugDumper
from facevitals.io.sources import VideoSource
from facevitals.runtime.analysis import WindowAnalysis
from facevitals.runtime.core import PipelineComponents, PipelineCore, WindowResult, median_or_none

_log = get_logger("runtime")


@dataclass
class OfflineResult:
    records: list[OutputRecord]
    windows: list[WindowResult]
    frame_t_sec: np.ndarray  # (N,)
    frame_locked: np.ndarray  # (N,) bool
    frame_luminance: np.ndarray  # (N,)
    ita_deg: float | None
    whole_clip: WindowAnalysis | None = None
    final_window: WindowAnalysis | None = None
    extras: dict = field(default_factory=dict)  # for post-pass hooks

    @property
    def window_hrs_bpm(self) -> np.ndarray:
        return np.array([w.record.hr_bpm for w in self.windows if w.record.hr_bpm is not None])

    @property
    def hr_median_bpm(self) -> float | None:
        hrs = self.window_hrs_bpm
        return float(np.median(hrs)) if hrs.size else None


class OfflineRunner:
    def __init__(
        self,
        cfg: FaceVitalsConfig,
        components: PipelineComponents | None = None,
        post_pass: Callable[[OfflineResult], OfflineResult] | None = None,
    ) -> None:
        self.cfg = cfg
        self.components = components or PipelineComponents.build(cfg)
        self.post_pass = post_pass

    def run(
        self, source: VideoSource, dumper: DebugDumper | None = None, max_frames: int | None = None
    ) -> OfflineResult:
        self.components.reset()  # new recording: no tracks, no target, no HR state
        core = PipelineCore(self.cfg, self.components, dumper, keep_all_samples=True)
        t, locked, lum = [], [], []
        for frame in source:
            core.push_frame(frame)
            fr = core.last_frame
            t.append(fr.t_sec)
            locked.append(fr.subject.state == LockState.LOCKED)
            lum.append(fr.quality.luminance)
            if max_frames is not None and frame.index + 1 >= max_frames:
                break
        result = OfflineResult(
            records=[w.record for w in core.window_results],
            windows=core.window_results,
            frame_t_sec=np.asarray(t),
            frame_locked=np.asarray(locked, bool),
            frame_luminance=np.asarray(lum),
            ita_deg=median_or_none(core.ita_samples),
        )
        self._whole_clip_estimates(core, result)
        return self.post_pass(result) if self.post_pass else result

    def _whole_clip_estimates(self, core: PipelineCore, result: OfflineResult) -> None:
        t_first, n = core.buffer.t_first, len(core.buffer)
        if t_first is None or n < 2 or not result.frame_locked[-1]:
            _log.warning("No locked target at the end of the clip; no whole-clip estimates")
            return
        t_last = float(result.frame_t_sec[-1])
        span = t_last - t_first
        win = self.cfg.signals.window_sec
        if span >= win:
            result.final_window = core.analyze_window(t_last, win, label="final_window")
        # Whole clip: all samples since the last buffer reset (the target's continuous track).
        result.whole_clip = core.analyze_window(t_last, span, label="whole_clip")
