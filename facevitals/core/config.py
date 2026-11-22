"""Typed configuration: YAML file -> nested dataclasses.

Stage: all (infrastructure).
Inputs: a YAML file (e.g. ``configs/default.yaml``) and optional overrides.
Outputs: a ``FaceVitalsConfig`` object.

Why it exists:
    Code style rule 3: no magic numbers. Every threshold lives here, with its
    unit and meaning in a comment. The dataclass defaults ARE the defaults;
    ``configs/default.yaml`` mirrors them for readability, and a unit test
    checks that the two stay in sync.

Design choice (see docs/DESIGN_NOTES.md):
    Plain dataclasses + a ~60-line loader instead of pydantic. One less
    dependency, and the loader is short enough to read. The loader is strict:
    unknown keys and wrong types raise ``ConfigError`` with the full key path,
    so a typo in YAML never silently falls back to a default.

Each milestone adds its own section dataclass here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml


class ConfigError(ValueError):
    """Raised for invalid configuration, with the offending key path."""


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaptureConfig:
    """Stage 1: video sources."""

    # Live camera only. OpenCV device index.
    camera_index: int = 0
    # Requested camera resolution in pixels; the driver may choose another one (logged).
    camera_width: int = 1280
    camera_height: int = 720
    # Requested camera frame rate in Hz. Timestamps always come from the real clock.
    camera_fps: float = 30.0
    # A container timestamp step larger than this many nominal frame periods
    # is logged as a gap (a warning, not an error: the source never drops frames).
    gap_warn_periods: float = 1.5

    def __post_init__(self) -> None:
        _require(self.camera_fps > 0, "capture.camera_fps must be > 0")
        _require(self.gap_warn_periods > 1.0, "capture.gap_warn_periods must be > 1")


@dataclass(frozen=True)
class OutputConfig:
    """Stage 9: where output records go."""

    # Name of a registered OutputSink ("jsonl").
    sink: str = "jsonl"
    # Output path for file sinks; None means "next to the run's other outputs".
    path: str | None = None


@dataclass(frozen=True)
class LoggingConfig:
    """Logging levels (Python logging names)."""

    level: str = "INFO"
    # Per-stage overrides, e.g. {capture: DEBUG}.
    stage_levels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DebugConfig:
    """Per-stage debug dumps (Section 7)."""

    # Directory for dumps; None disables dumping. Overridden by --debug-dump.
    dump_dir: str | None = None


@dataclass(frozen=True)
class SyntheticConfig:
    """Synthetic test video with a known HR (debug/synthetic.py).

    Pixel values are 8-bit (0-255). Colours are given in RGB order.
    """

    hr_bpm: float = 72.0  # true heart rate, beats per minute
    duration_sec: float = 20.0  # clip length, seconds
    fps: float = 30.0  # nominal frame rate, Hz
    width: int = 320  # frame width, pixels
    height: int = 240  # frame height, pixels
    patch_fraction: float = 0.5  # skin patch side / frame side (0-1)
    skin_rgb: tuple[float, float, float] = (190.0, 140.0, 115.0)  # mean skin colour, RGB
    background_rgb: tuple[float, float, float] = (60.0, 60.0, 60.0)  # background colour, RGB
    # Relative pulsatile modulation of skin intensity in the strongest channel
    # (0.005 = 0.5 %). Real rPPG amplitudes are roughly 0.1-1 %.
    pulse_amplitude: float = 0.005
    # Relative pulse strength per channel (R, G, B). Approximates the blood-volume
    # pulse signature of skin, de Haan & van Leest 2014 (green strongest).
    pulse_rgb_weights: tuple[float, float, float] = (0.33, 0.77, 0.53)
    # Relative amplitude of the second harmonic (dicrotic shape), 0 = pure sine.
    second_harmonic: float = 0.25
    noise_std: float = 2.0  # Gaussian sensor noise std, 8-bit units (also dithers quantisation)
    flicker_hz: float = 0.0  # global illumination flicker frequency, Hz (0 = off)
    flicker_amplitude: float = 0.0  # relative flicker amplitude (0.02 = 2 %)
    motion_amplitude_px: float = 0.0  # patch translation amplitude, pixels (0 = static)
    motion_hz: float = 0.2  # patch translation frequency, Hz
    light_gain: float = 1.0  # scene brightness multiplier, <1 simulates low light
    jpeg_quality: int | None = None  # per-frame JPEG compression quality 1-100, None = off
    drop_probability: float = 0.0  # probability that a frame is dropped (0-1)
    timestamp_jitter_sec: float = 0.0  # std of Gaussian jitter on frame timestamps, s
    seed: int = 0  # random seed (deterministic runs)
    # Optional face image: if set, the frame is this image (resized) and the pulse
    # modulates its skin pixels (YCrCb mask) instead of a drawn patch.
    face_image: str | None = None

    def __post_init__(self) -> None:
        _require(20.0 <= self.hr_bpm <= 240.0, "synthetic.hr_bpm must be in [20, 240]")
        _require(self.duration_sec > 0 and self.fps > 0, "synthetic duration/fps must be > 0")
        _require(0.0 < self.patch_fraction <= 1.0, "synthetic.patch_fraction must be in (0, 1]")
        _require(0.0 <= self.drop_probability < 1.0, "synthetic.drop_probability in [0, 1)")
        _require(self.light_gain > 0, "synthetic.light_gain must be > 0")
        if self.jpeg_quality is not None:
            _require(1 <= self.jpeg_quality <= 100, "synthetic.jpeg_quality must be in [1, 100]")


@dataclass(frozen=True)
class PluginConfig:
    """Selects a registered plug-in by name and passes ``params`` to its constructor."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)


# ---- Stage 2 ---------------------------------------------------------------


@dataclass(frozen=True)
class TrackerConfig:
    """Kalman box tracker with IoU + Hungarian association (SORT-style)."""

    iou_min: float = 0.2  # minimum IoU for a detection-to-track match (0-1)
    max_misses: int = 15  # frames a track may go unmatched before it is deleted
    min_hits: int = 3  # matched frames before a track counts as confirmed
    # Kalman noise (pixel^2 units on centre/scale). Values follow SORT (Bewley et al. 2016).
    process_noise: float = 1.0
    measurement_noise: float = 10.0


@dataclass(frozen=True)
class TargetLockConfig:
    """Target designation and lock state machine."""

    stable_frames: int = 5  # a face must be tracked this many frames before locking
    # Candidate score = area_fraction_norm - center_weight * distance_from_centre_norm
    center_weight: float = 0.5
    # Target unmatched for longer than this (s) -> LOST, buffers reset (hard rule 3).
    t_hold_sec: float = 1.0


@dataclass(frozen=True)
class SubjectConfig:
    detector: PluginConfig = field(
        default_factory=lambda: PluginConfig(
            "yunet", {"model_path": "models/face_detection_yunet.onnx", "score_thresh": 0.6}
        )
    )
    # Run the detector every N frames; always when no target is locked or it went unmatched.
    detect_every_n: int = 1
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    lock: TargetLockConfig = field(default_factory=TargetLockConfig)

    def __post_init__(self) -> None:
        _require(self.detect_every_n >= 1, "subject.detect_every_n must be >= 1")


# ---- Stage 3 / 4 -------------------------------------------------------------


@dataclass(frozen=True)
class GeometryConfig:
    landmarker: PluginConfig = field(
        default_factory=lambda: PluginConfig(
            "mediapipe_facemesh", {"model_path": "models/face_landmarker.task"}
        )
    )


@dataclass(frozen=True)
class RegionsConfig:
    # ROI names from facevitals/regions/roi_definitions.py.
    rois: tuple[str, ...] = (
        "forehead",
        "left_cheek",
        "right_cheek",
        "left_periocular",
        "right_periocular",
    )
    skin_masker: PluginConfig = field(default_factory=lambda: PluginConfig("ycrcb", {}))
    # ROI is invalid if less than this fraction of its pixels are skin (occlusion, beard, mask).
    min_skin_fraction: float = 0.5
    min_pixels: int = 50  # ROI is invalid with fewer skin pixels than this
    # ITA (skin-tone angle) is sampled every N frames, only on well-lit frames.
    ita_every_n_frames: int = 10
    ita_luminance_range: tuple[float, float] = (60.0, 220.0)  # 8-bit mean luma


# ---- Stages 5-8 ----------------------------------------------------------------


@dataclass(frozen=True)
class SignalsConfig:
    fs_hz: float = 30.0  # uniform resampling rate for traces, Hz
    window_sec: float = 10.0  # analysis window length, s
    hop_sec: float = 1.0  # time between windows / output records, s
    # Interpolated gaps longer than gap_mark_sec are marked; longer than max_gap_sec
    # make the ROI unusable in that window.
    gap_mark_sec: float = 0.1
    max_gap_sec: float = 0.5
    # An ROI is dropped from a window if it was invalid in more than this fraction of frames.
    max_invalid_fraction: float = 0.3

    def __post_init__(self) -> None:
        _require(self.fs_hz > 0 and self.window_sec > 0 and self.hop_sec > 0, "signals > 0")
        _require(self.max_gap_sec >= self.gap_mark_sec, "signals.max_gap_sec >= gap_mark_sec")


def _default_conditioning_steps() -> list[PluginConfig]:
    return [
        PluginConfig("ratio_detrend", {"trend_cutoff_hz": 0.3}),
        PluginConfig("bandpass", {"low_hz": 0.7, "high_hz": 3.5, "order": 4}),
    ]


@dataclass(frozen=True)
class ConditioningConfig:
    # Ordered list of steps (facevitals/signals/conditioner.py). Remove a step to ablate it.
    steps: list[PluginConfig] = field(default_factory=_default_conditioning_steps)


@dataclass(frozen=True)
class PulseConfig:
    classical: tuple[str, ...] = ("pos", "chrom", "green")  # TRACE_EXTRACTORS names
    # Also run the extractors on the pixel-weighted mean of all valid ROIs.
    include_combined_roi: bool = True
    band_hz: tuple[float, float] = (0.7, 3.5)  # plausible HR band, Hz (42-210 BPM)
    snr_delta_hz: float = 0.1  # half-width around the peak and its 2nd harmonic for SNR, Hz
    snr_floor_db: float = 0.0  # fusion weight ~ max(SNR - floor, 0); 0 dB per the design


@dataclass(frozen=True)
class HrConfig:
    welch_segment_sec: float = 8.0  # Welch segment length (<= window), s
    welch_overlap: float = 0.75  # segment overlap fraction
    nfft_min: int = 4096  # zero-padding for a fine frequency grid
    # Confidence = sigmoid((SNR - snr_mid_db) / snr_scale_db) * min(1, n_valid_rois / rois_full)
    conf_snr_mid_db: float = 3.0
    conf_snr_scale_db: float = 2.0
    conf_rois_full: int = 3
    min_confidence: float = 0.0  # below this, HR is withheld and NO_SIGNAL is reported


@dataclass(frozen=True)
class StatusConfig:
    # MASKED_PARTIAL: one of these ROIs is invalid while at least one other ROI is valid.
    lower_face_rois: tuple[str, ...] = ("left_cheek", "right_cheek")


@dataclass(frozen=True)
class FaceVitalsConfig:
    """Top-level configuration. One field per section."""

    capture: CaptureConfig = field(default_factory=CaptureConfig)
    subject: SubjectConfig = field(default_factory=SubjectConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    regions: RegionsConfig = field(default_factory=RegionsConfig)
    signals: SignalsConfig = field(default_factory=SignalsConfig)
    conditioning: ConditioningConfig = field(default_factory=ConditioningConfig)
    pulse: PulseConfig = field(default_factory=PulseConfig)
    hr: HrConfig = field(default_factory=HrConfig)
    status: StatusConfig = field(default_factory=StatusConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> FaceVitalsConfig:
    """Load a config file and apply overrides on top of the dataclass defaults.

    Args:
        path: YAML file. Keys not present keep their default. None = defaults only.
        overrides: nested dict applied after the file, e.g. {"debug": {"dump_dir": "d"}}.
    """
    data: dict = {}
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    data = _deep_merge(data, overrides or {})
    return _build(FaceVitalsConfig, data, "config")


def build_dataclass(cls: type, data: dict, path: str = "config") -> Any:
    """Strictly build any config dataclass from a dict (used by the eval config)."""
    return _build(cls, data, path)


def config_to_dict(cfg: Any) -> dict:
    """Plain-dict view of a config (for dumps and reports)."""
    return dataclasses.asdict(cfg)


def config_hash(cfg: Any) -> str:
    """Short, stable hash of a config; reports are stamped with it."""
    blob = json.dumps(config_to_dict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _deep_merge(base: dict, extra: dict) -> dict:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _build(cls: type, data: Any, path: str) -> Any:
    """Build dataclass ``cls`` from a dict, recursing into nested sections."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}; allowed: {sorted(known)}")
    kwargs = {name: _convert(hints[name], value, f"{path}.{name}") for name, value in data.items()}
    try:
        return cls(**kwargs)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _convert(tp: Any, value: Any, path: str) -> Any:
    """Check/convert one value against its type annotation."""
    if is_dataclass(tp):
        return _build(tp, value, path)
    origin, args = get_origin(tp), get_args(tp)
    if origin in (Union, types.UnionType):  # Optional[X] / X | None
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) != 1:
            raise ConfigError(f"{path}: unsupported union type {tp}")
        return _convert(non_none[0], value, path)
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:  # tuple[X, ...]
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {value!r}")
        return tuple(_convert(args[0], v, f"{path}[{i}]") for i, v in enumerate(value))
    if origin is tuple:
        if not isinstance(value, (list, tuple)) or len(value) != len(args):
            raise ConfigError(f"{path}: expected a list of {len(args)} values, got {value!r}")
        return tuple(
            _convert(a, v, f"{path}[{i}]") for i, (a, v) in enumerate(zip(args, value, strict=True))
        )
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {value!r}")
        return [_convert(args[0], v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {value!r}")
        return dict(value)
    return _convert_scalar(tp, value, path)


def _convert_scalar(tp: Any, value: Any, path: str) -> Any:
    # bool is a subclass of int in Python; never accept True where a number is meant.
    if tp is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if tp in (int, str, bool):
        if isinstance(value, tp) and not (tp is int and isinstance(value, bool)):
            return value
        raise ConfigError(f"{path}: expected {tp.__name__}, got {value!r}")
    if tp is float:
        raise ConfigError(f"{path}: expected a number, got {value!r}")
    return value  # Any / untyped
