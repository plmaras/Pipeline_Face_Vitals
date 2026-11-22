"""Data contracts between pipeline stages.

Stage: all (shared vocabulary of the pipeline).
Inputs/outputs: none; this module only defines immutable message types.

Why it exists:
    Every stage talks to the next one only through the dataclasses below. Keeping
    them in one file makes it easy to see what flows where, and lets us add shape
    checks at every stage boundary (Section 4 of the build prompt).

Conventions:
    * Units are in field names: ``t_sec``, ``fs_hz``, ``hr_bpm``.
    * Images are ``uint8`` BGR (OpenCV order). Colour *traces* are RGB order.
    * Messages holding NumPy arrays use ``eq=False``: element-wise ``==`` on
      arrays is ambiguous, so equality falls back to identity.
    * Fields marked "extension point" are always ``None`` / default in pass 1.
      They exist so deferred modules can fill them without changing the contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

BBoxXYXY = tuple[float, float, float, float]
"""Bounding box as (x_min, y_min, x_max, y_max) in pixel coordinates."""


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class LockState(str, Enum):
    """Target-lock state of the subject manager (stage 2).

    Pass 1 uses only SEARCHING / LOCKED / LOST. Pass 3 adds HOLD,
    REACQUIRING and SWITCH_SUSPECTED inside the same state-machine class.
    """

    SEARCHING = "SEARCHING"
    LOCKED = "LOCKED"
    LOST = "LOST"


class SubjectEvent(str, Enum):
    """Events emitted by stage 2 that later stages must react to."""

    TARGET_ACQUIRED = "TARGET_ACQUIRED"
    TARGET_LOST = "TARGET_LOST"
    # Signal buffers (stage 5) and the HR estimator (stage 8) must clear their state.
    BUFFER_RESET = "BUFFER_RESET"


class StatusFlag(str, Enum):
    """Status flags attached to every output record (stage 9).

    Pass 1 sets OK, NO_SIGNAL, TARGET_LOST and MASKED_PARTIAL. The other
    members are reserved so that later passes do not change the output schema.
    """

    OK = "OK"
    NO_SIGNAL = "NO_SIGNAL"
    TARGET_LOST = "TARGET_LOST"
    MASKED_PARTIAL = "MASKED_PARTIAL"
    LOW_LIGHT = "LOW_LIGHT"  # reserved (pass 2)
    LOW_QUALITY = "LOW_QUALITY"  # reserved (pass 5)
    ID_SWITCH = "ID_SWITCH"  # reserved (pass 3)


# ---------------------------------------------------------------------------
# Stage 1: capture
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Frame:
    """One captured video frame.

    Attributes:
        image_bgr: (H, W, 3) uint8, BGR order. Raw pixels, never enhanced.
        t_sec: real timestamp in seconds (container PTS or capture clock),
            relative to the first frame of the source. Never derived from a
            nominal fps unless the source cannot provide timestamps (logged).
        index: 0-based index of the frame as delivered by the source.
    """

    image_bgr: np.ndarray
    t_sec: float
    index: int

    def __post_init__(self) -> None:
        img = self.image_bgr
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Frame.image_bgr must be (H, W, 3), got {img.shape}")
        if img.dtype != np.uint8:
            raise ValueError(f"Frame.image_bgr must be uint8, got {img.dtype}")


@dataclass(frozen=True)
class FrameQuality:
    """Per-frame quality measures (stage 1).

    Attributes:
        luminance: mean luma (Rec. 601) in 8-bit units, 0-255. This is a pixel
            statistic, not lux: it depends on exposure and gain.
        noise, blur, blockiness: extension points (pass 5), always None now.
    """

    luminance: float
    noise: float | None = None
    blur: float | None = None
    blockiness: float | None = None


# ---------------------------------------------------------------------------
# Stage 2: subject manager
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Detection:
    """One face found by a detector.

    Attributes:
        bbox_xyxy: face box in pixels.
        score: detector confidence, 0-1.
        keypoints5: optional (5, 2) float32 (eyes, nose, mouth corners), pixels.
    """

    bbox_xyxy: BBoxXYXY
    score: float
    keypoints5: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.keypoints5 is not None and self.keypoints5.shape != (5, 2):
            raise ValueError(f"Detection.keypoints5 must be (5, 2), got {self.keypoints5.shape}")


@dataclass(frozen=True)
class SubjectState:
    """Output of stage 2 for one frame.

    Attributes:
        bbox_xyxy: target box, or None if no target.
        track_id: tracker ID of the target, or None.
        id_conf: confidence that this is the designated target, 0-1. In pass 1
            this is the tracker's confidence; pass 3 adds re-ID verification.
        state: current lock state.
        events: events raised on this frame (e.g. BUFFER_RESET).
    """

    bbox_xyxy: BBoxXYXY | None
    track_id: int | None
    id_conf: float
    state: LockState
    events: tuple[SubjectEvent, ...] = ()


# ---------------------------------------------------------------------------
# Stage 3: face geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FaceGeometry:
    """Landmarks of the target face.

    Attributes:
        landmarks_xyz: (N, 3) float32. x, y in full-frame pixels; z relative
            depth as returned by the landmarker. N = 468 or 478 for Face Mesh.
        pose_ypr_deg: extension point (pass 3): (yaw, pitch, roll) in degrees.
        motion_vec: extension point (pass 3): per-frame motion reference signals.
    """

    landmarks_xyz: np.ndarray
    pose_ypr_deg: tuple[float, float, float] | None = None
    motion_vec: np.ndarray | None = None

    def __post_init__(self) -> None:
        lm = self.landmarks_xyz
        if lm.ndim != 2 or lm.shape[1] != 3:
            raise ValueError(f"FaceGeometry.landmarks_xyz must be (N, 3), got {lm.shape}")


# ---------------------------------------------------------------------------
# Stage 4: regions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RoiMeasurement:
    """Measurement of one region of interest in one frame.

    Attributes:
        name: ROI name, e.g. "forehead", "left_cheek".
        sub_id: extension point (pass 4, pigment clustering); always 0 now.
        mean_rgb: (3,) float64, mean over valid skin pixels, RGB order, 0-255.
            Computed from RAW pixels only.
        n_pixels: number of skin pixels averaged.
        skin_fraction: skin pixels / ROI pixels, 0-1.
        valid: False when too little skin is visible (occlusion, beard, mask).
        pose_weight: extension point (pass 3); always 1.0 now.
    """

    name: str
    mean_rgb: np.ndarray
    n_pixels: int
    skin_fraction: float
    valid: bool
    sub_id: int = 0
    pose_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.mean_rgb.shape != (3,):
            raise ValueError(f"RoiMeasurement.mean_rgb must be (3,), got {self.mean_rgb.shape}")

    @property
    def key(self) -> str:
        """Unique trace key, e.g. 'forehead' or 'forehead#1' for sub-ROIs."""
        return self.name if self.sub_id == 0 else f"{self.name}#{self.sub_id}"


# ---------------------------------------------------------------------------
# Stage 5: traces
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TraceWindow:
    """A uniformly resampled analysis window (stage 5 -> stages 6-8).

    Attributes:
        t_sec: (T,) float64, uniform time grid in seconds.
        fs_hz: sampling rate of the grid.
        traces: ROI key -> (T, 3) float32 mean RGB, RGB order.
        gaps_mask: (T,) bool, True where samples were interpolated across a gap.
        crops: optional (T, H, W, 3) uint8 face crops for deep models, RGB order.
        reference_traces: extension point (pass 2/3): named reference signals,
            e.g. background patch RGB for NLMS illumination removal. Empty now.
    """

    t_sec: np.ndarray
    fs_hz: float
    traces: dict[str, np.ndarray]
    gaps_mask: np.ndarray
    crops: np.ndarray | None = None
    reference_traces: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.t_sec.shape[0]
        if self.t_sec.ndim != 1:
            raise ValueError(f"TraceWindow.t_sec must be (T,), got {self.t_sec.shape}")
        if self.gaps_mask.shape != (n,):
            raise ValueError(f"TraceWindow.gaps_mask must be ({n},), got {self.gaps_mask.shape}")
        for key, tr in {**self.traces, **self.reference_traces}.items():
            if tr.shape[0] != n or tr.ndim != 2:
                raise ValueError(f"TraceWindow trace '{key}' must be ({n}, C), got {tr.shape}")
        if self.crops is not None and (self.crops.ndim != 4 or self.crops.shape[0] != n):
            raise ValueError(f"TraceWindow.crops must be ({n}, H, W, 3), got {self.crops.shape}")


# ---------------------------------------------------------------------------
# Stage 7: pulse
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PulseCandidate:
    """One candidate pulse signal (from one extractor on one ROI or clip).

    Attributes:
        signal: (T,) float32 pulse waveform on the window's time grid.
        fs_hz: sampling rate of ``signal``.
        source: extractor name, e.g. "pos", "chrom", "facephys".
        roi: ROI key it came from, or "face" for video-based models.
        snr_db: spectral SNR in dB (Section 3, stage 7).
        weight: normalised fusion weight, 0-1.
    """

    signal: np.ndarray
    fs_hz: float
    source: str
    roi: str
    snr_db: float
    weight: float

    def __post_init__(self) -> None:
        if self.signal.ndim != 1:
            raise ValueError(f"PulseCandidate.signal must be (T,), got {self.signal.shape}")


# ---------------------------------------------------------------------------
# Stage 8 and 9: HR and output
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HrEstimate:
    """HR estimate for one window.

    Attributes:
        hr_bpm: heart rate, or None when there is no reliable signal.
        confidence: 0-1.
        variance: HR variance in bpm^2 (filled by the Kalman tracker in pass 2).
        flags: status flags for this estimate.
    """

    hr_bpm: float | None
    confidence: float
    variance: float | None
    flags: tuple[StatusFlag, ...]


@dataclass(frozen=True)
class OutputRecord:
    """Small, bandwidth-friendly output record (one per window hop).

    Hard rule 4: no HR value without a confidence and flags. This is enforced
    in ``__post_init__``, so an invalid record cannot even be constructed.

    Attributes:
        t_sec: end time of the analysis window.
        track_id: target track ID, or None.
        hr_bpm: heart rate, or None (then flags contain NO_SIGNAL or TARGET_LOST).
        confidence: 0-1.
        flags: at least one flag; OK alone means everything was fine.
        rois: compact list of ROIs that contributed, e.g. "F+LC+RC".
    """

    t_sec: float
    track_id: int | None
    hr_bpm: float | None
    confidence: float
    flags: tuple[StatusFlag, ...]
    rois: str = ""

    def __post_init__(self) -> None:
        if not self.flags:
            raise ValueError("OutputRecord.flags must not be empty (hard rule 4)")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"OutputRecord.confidence must be in [0, 1], got {self.confidence}")
        if self.hr_bpm is None and StatusFlag.OK in self.flags:
            raise ValueError("OutputRecord without HR cannot carry the OK flag")

    def to_json_dict(self) -> dict:
        """Compact dict for JSON lines, e.g. {"t": 12.0, "hr": 72.4, ...}."""
        return {
            "t": round(self.t_sec, 3),
            "id": self.track_id,
            "hr": None if self.hr_bpm is None else round(self.hr_bpm, 1),
            "conf": round(self.confidence, 3),
            "flags": [f.value for f in self.flags],
            "rois": self.rois,
        }
