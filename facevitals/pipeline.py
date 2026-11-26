"""The pipeline: frames in, heart-rate records out.

    pipe = Pipeline(cfg)
    for image, t in read_video("clip.mp4"):
        record = pipe.push_frame(image, t)      # an HrRecord every hop_sec, else None
    result = process_video("clip.mp4", cfg)     # whole file + per-video estimates

Per frame: face.step -> roi.measure_rois -> buffer.add
Every hop_sec: buffer.window -> signals.condition -> pulse.estimate_hr -> HrRecord

Every record carries a confidence and flags. HR is None whenever we do not trust it:
    TARGET_LOST    no face locked
    NO_SIGNAL      window not full yet (first window_sec seconds), or no usable pulse
    MASKED_PARTIAL cheeks unusable (mask/occlusion) while other regions still work
    OK             HR given, nothing to report
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from facevitals.face import FaceTracker
from facevitals.pulse import HrResult, estimate_hr
from facevitals.roi import SHORT_NAMES, ita_from_pixels, measure_rois
from facevitals.signals import TraceBuffer, condition
from facevitals.video import mean_luminance, read_video


@dataclass
class HrRecord:
    t_sec: float
    hr_bpm: float | None
    confidence: float
    flags: list[str]
    rois: str = ""  # regions that contributed, e.g. "F+LC+RC"

    def __post_init__(self) -> None:
        if not self.flags:
            raise ValueError("every record needs at least one flag")
        if self.hr_bpm is None and "OK" in self.flags:
            raise ValueError("a record without HR cannot be OK")

    def to_dict(self) -> dict:
        hr = None if self.hr_bpm is None else round(self.hr_bpm, 1)
        return {"t": round(self.t_sec, 2), "hr": hr, "conf": round(self.confidence, 3),
                "flags": self.flags, "rois": self.rois}  # fmt: skip


class Pipeline:
    def __init__(self, cfg: SimpleNamespace, face=None, roi_fn=None):
        """``face`` and ``roi_fn`` can be replaced (tests use stand-ins without models)."""
        self.cfg = cfg
        self.face = face or FaceTracker(cfg)
        self.roi_fn = roi_fn or measure_rois
        self.buffer = TraceBuffer()
        self.last_result: HrResult | None = None
        # Deep models (optional): they need the face crop of every frame.
        self.deep_models = []
        if cfg.deep.models:
            from facevitals.deep import DeepModel, FaceCropper

            self.deep_models = [
                DeepModel(m["name"], m.get("weights"), cfg.deep.device) for m in cfg.deep.models
            ]
            self.cropper = FaceCropper(cfg.deep.box_scale, cfg.deep.box_move_tolerance, cfg.deep.crop_size)
        self.reset()

    def reset(self) -> None:
        """Call before a new video."""
        self.face.reset()
        self._clear_buffers()
        self.next_output_t: float | None = None
        self.ita_samples: list[float] = []
        self.locked = False
        self.n_frames = 0

    def _clear_buffers(self) -> None:
        self.buffer.reset()
        self.crop_t: list[float] = []
        self.crops: list[np.ndarray] = []
        if self.deep_models:
            self.cropper.reset()

    def push_frame(self, image_bgr: np.ndarray, t_sec: float) -> HrRecord | None:
        face = self.face.step(image_bgr, t_sec)
        if face.reset:
            self._clear_buffers()  # new or lost target: never mix two faces' signals
        self.locked = face.locked
        if face.locked:
            samples, skin_pixels = self.roi_fn(image_bgr, face.landmarks, self.cfg.roi)
            self.buffer.add(t_sec, samples)
            if self.deep_models:
                self.crop_t.append(t_sec)
                self.crops.append(self.cropper.crop(image_bgr, face.box))
            if self._want_ita(image_bgr):
                ita = ita_from_pixels(skin_pixels)
                if ita is not None:
                    self.ita_samples.append(ita)
        self.n_frames += 1

        if self.next_output_t is None:
            self.next_output_t = t_sec + self.cfg.signals.hop_sec
        if t_sec < self.next_output_t:
            return None
        while self.next_output_t <= t_sec:  # after a long frame gap, skip missed outputs
            self.next_output_t += self.cfg.signals.hop_sec
        return self._record(t_sec)

    def _record(self, t_sec: float) -> HrRecord:
        self.last_result = None
        if not self.locked:
            return HrRecord(t_sec, None, 0.0, ["TARGET_LOST"])
        if self.buffer.duration_sec < self.cfg.signals.window_sec:
            return HrRecord(t_sec, None, 0.0, ["NO_SIGNAL"])  # still filling the first window
        result = self.last_result = self.analyze(t_sec, self.cfg.signals.window_sec)
        flags = [] if result.hr_bpm is not None else ["NO_SIGNAL"]
        usable = set(self.last_window.traces)  # ROIs with enough skin in this window
        checked = [r for r in self.cfg.roi.masked_check if r in self.cfg.roi.names]
        if usable and any(r not in usable for r in checked):
            flags.append("MASKED_PARTIAL")
        order = [*self.cfg.roi.names, "face"]
        rois = "+".join(SHORT_NAMES.get(r, r) for r in order if r in result.rois_used)
        return HrRecord(t_sec, result.hr_bpm, result.confidence, flags or ["OK"], rois)

    def analyze(self, t_end: float, window_sec: float) -> HrResult:
        """Signal processing on the window [t_end - window_sec, t_end]."""
        s = self.cfg.signals
        self.last_window = self.buffer.window(t_end, window_sec, s)
        traces = {roi: condition(rgb, s) for roi, rgb in self.last_window.traces.items()}
        deep_pulses = self._deep_pulses(self.last_window.t_sec) if self.deep_models else {}
        return estimate_hr(traces, self.last_window.pixels, self.cfg.pulse, s.fs_hz, s.band_hz, deep_pulses)

    def _deep_pulses(self, grid: np.ndarray) -> dict[str, np.ndarray]:
        """Run every deep model on the face crops of this window (resampled to the grid)."""
        from facevitals.deep import frames_on_grid

        clip, reason = frames_on_grid(np.asarray(self.crop_t), np.asarray(self.crops), grid,
                                      self.cfg.signals.max_gap_sec)  # fmt: skip
        if clip is None:
            self.last_window.dropped["face"] = reason
            return {}
        return {m.name: m.predict(clip) for m in self.deep_models}

    def _want_ita(self, image_bgr: np.ndarray) -> bool:
        lo, hi = self.cfg.ita.luminance_range
        return self.n_frames % self.cfg.ita.every_n_frames == 0 and lo <= mean_luminance(image_bgr) <= hi


@dataclass
class VideoResult:
    records: list[HrRecord]
    windows: list[dict] = field(default_factory=list)  # per output: candidates, dropped ROIs (debug)
    hr_median_bpm: float | None = None  # (a) median of the window HRs
    hr_whole_bpm: float | None = None  # (b) one estimate over the whole video
    hr_last_window_bpm: float | None = None  # (c) the last window_sec seconds
    ita_deg: float | None = None  # skin tone angle (median over well-lit frames)
    locked_fraction: float = 0.0  # share of frames with a locked face
    duration_sec: float = 0.0


def process_video(path: str | Path, cfg: SimpleNamespace, pipeline: Pipeline | None = None,
                  frames=None) -> VideoResult:  # fmt: skip
    """Run the pipeline over a whole video and compute the per-video estimates.

    ``pipeline`` lets you reuse loaded models across videos; ``frames`` replaces
    read_video(path) with any iterator of (image_bgr, t_sec) (tests, synthetic video).
    """
    pipe = pipeline or Pipeline(cfg)
    pipe.reset()
    records, windows, n_locked, t_first, t_last = [], [], 0, None, 0.0
    for image, t in frames if frames is not None else read_video(path):
        t_first = t if t_first is None else t_first
        t_last = t
        rec = pipe.push_frame(image, t)
        n_locked += pipe.locked
        if rec is not None:
            records.append(rec)
            if pipe.last_result is not None:  # a window was analysed for this record
                windows.append(_window_debug(rec, pipe))

    hrs = [r.hr_bpm for r in records if r.hr_bpm is not None]
    out = VideoResult(records, windows, float(np.median(hrs)) if hrs else None)
    out.ita_deg = float(np.median(pipe.ita_samples)) if pipe.ita_samples else None
    out.locked_fraction = n_locked / max(pipe.n_frames, 1)
    out.duration_sec = t_last - (t_first or 0.0)
    if pipe.locked and pipe.buffer.duration_sec >= cfg.signals.window_sec:
        out.hr_last_window_bpm = pipe.analyze(t_last, cfg.signals.window_sec).hr_bpm
        out.hr_whole_bpm = pipe.analyze(t_last, pipe.buffer.duration_sec).hr_bpm
    return out


def _window_debug(rec: HrRecord, pipe: Pipeline) -> dict:
    """What happened in one window: use this first when an HR looks wrong."""
    res = pipe.last_result
    return {
        "t": round(rec.t_sec, 2), "hr": rec.to_dict()["hr"], "flags": rec.flags,
        "snr_db": None if res.snr_db is None else round(res.snr_db, 2),
        "dropped_rois": pipe.last_window.dropped,
        "candidates": [{**c, "snr_db": round(c["snr_db"], 2), "weight": round(c["weight"], 3)}
                       for c in res.candidates],
    }  # fmt: skip
