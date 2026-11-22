"""Synthetic test video with a known heart rate.

Stage: testing / debugging (Section 7).
Inputs: ``SyntheticConfig``.
Outputs: ``Frame``s (in memory) or a lossless video file + ground-truth sidecar.

Why it exists:
    Unit tests and stage sanity checks need video where the true HR is known
    exactly. We render a skin-coloured patch on a background and modulate its
    colour with a pulse waveform, then optionally add the nuisances the real
    pipeline must survive: sensor noise, illumination flicker, motion, low
    light, compression and frame drops / timestamp jitter.

Signal model (per frame at time t, per channel c in R, G, B):
    skin_c(t) = skin_rgb_c * (1 + A * w_c * p(t))
    p(t)      = normalised( sin(2 pi f t) + h * sin(4 pi f t) )
    scene(t)  = light_gain * (1 + flicker(t)) * [skin on background]
    pixel     = clip(scene + gaussian_noise, 0, 255) -> uint8 (-> optional JPEG)

    w = pulse_rgb_weights / max(pulse_rgb_weights), so the strongest channel
    (green, as in real skin) is modulated by exactly ``pulse_amplitude``.
    Multiplicative modulation matches the physics: the pulse changes the
    fraction of light reflected, so its absolute size scales with brightness,
    which is why low light hurts SNR.

Limitations (on purpose; this is a test signal, not a face simulator):
    * Patch mode has no face; use face-image mode (``face_image``) to exercise
      the detector and landmarker. The face is static apart from translation.
    * A written video file has a constant frame rate. Dropped frames and
      jittered timestamps are therefore stored in the sidecar ``.npz``; the
      in-memory ``SyntheticVideoSource`` yields the true timestamps directly.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from facevitals.core.config import SyntheticConfig
from facevitals.core.log import get_logger
from facevitals.core.types import BBoxXYXY, Frame
from facevitals.io.sources import VideoSource

_log = get_logger("debug")


@dataclass(frozen=True, eq=False)
class SyntheticSample:
    """One generated frame plus its ground truth."""

    frame: Frame
    pulse: float  # ground-truth pulse value p(t), unitless, roughly in [-1, 1]
    patch_xyxy: BBoxXYXY  # skin patch location in this frame, pixels


def pulse_waveform(t_sec: np.ndarray, hr_bpm: float, second_harmonic: float) -> np.ndarray:
    """Ground-truth pulse p(t), scaled so its peak absolute value is about 1.

    A pure sine is too easy for the harmonic logic in later stages; the second
    harmonic gives a more realistic, asymmetric pulse shape.
    """
    f_hz = hr_bpm / 60.0
    wave = np.sin(2 * np.pi * f_hz * t_sec) + second_harmonic * np.sin(4 * np.pi * f_hz * t_sec)
    return wave / (1.0 + abs(second_harmonic))


def frame_times(cfg: SyntheticConfig, rng: np.random.Generator) -> np.ndarray:
    """Timestamps (s) of the frames that survive dropping, strictly increasing."""
    n_nominal = int(round(cfg.duration_sec * cfg.fps))
    t = np.arange(n_nominal) / cfg.fps
    if cfg.timestamp_jitter_sec > 0:
        # Jitter never reorders frames: clip it to under half a period.
        half_period = 0.49 / cfg.fps
        t = t + np.clip(rng.normal(0, cfg.timestamp_jitter_sec, t.shape), -half_period, half_period)
    if cfg.drop_probability > 0:
        keep = rng.random(t.shape) >= cfg.drop_probability
        keep[0] = True  # always keep the first frame so t starts at ~0
        t = t[keep]
    return t - t[0]


def patch_box(cfg: SyntheticConfig, t_sec: float) -> tuple[int, int, int, int]:
    """Integer skin-patch box (x0, y0, x1, y1) at time t, including motion."""
    side = int(round(cfg.patch_fraction * min(cfg.width, cfg.height)))
    dx = cfg.motion_amplitude_px * np.sin(2 * np.pi * cfg.motion_hz * t_sec)
    dy = cfg.motion_amplitude_px * np.cos(2 * np.pi * cfg.motion_hz * t_sec)
    x0 = int(np.clip(round((cfg.width - side) / 2 + dx), 0, cfg.width - side))
    y0 = int(np.clip(round((cfg.height - side) / 2 + dy), 0, cfg.height - side))
    return x0, y0, x0 + side, y0 + side


@dataclass(frozen=True, eq=False)
class FaceScene:
    """Face-image mode: the base image (RGB float) and its skin mask."""

    base_rgb: np.ndarray  # (H, W, 3) float64, RGB 0-255
    skin_mask: np.ndarray  # (H, W) bool, pixels that receive the pulse


def load_face_scene(cfg: SyntheticConfig) -> FaceScene | None:
    """Load ``cfg.face_image`` resized to (width, height); None in patch mode."""
    if cfg.face_image is None:
        return None
    from facevitals.regions.skin import YCrCbSkinMasker

    image = cv2.imread(cfg.face_image, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read synthetic.face_image: {cfg.face_image}")
    image = cv2.resize(image, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA)
    skin = YCrCbSkinMasker().mask(image)
    return FaceScene(image[..., ::-1].astype(np.float64), skin)


def render_frame(
    cfg: SyntheticConfig,
    t_sec: float,
    pulse: float,
    rng: np.random.Generator,
    face: FaceScene | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Render one BGR uint8 frame for time ``t_sec`` and pulse value ``pulse``.

    Patch mode (face is None): skin patch on a flat background.
    Face mode: the face image, with the pulse applied to its skin pixels only.
    """
    weights = np.asarray(cfg.pulse_rgb_weights, dtype=np.float64)
    weights = weights / weights.max()
    gain_rgb = 1.0 + cfg.pulse_amplitude * weights * pulse  # (3,) multiplicative pulse

    if face is None:
        scene_rgb = np.empty((cfg.height, cfg.width, 3), dtype=np.float64)
        scene_rgb[:] = cfg.background_rgb
        x0, y0, x1, y1 = patch_box(cfg, t_sec)
        scene_rgb[y0:y1, x0:x1] = np.asarray(cfg.skin_rgb) * gain_rgb
    else:
        scene_rgb = face.base_rgb.copy()
        scene_rgb[face.skin_mask] *= gain_rgb
        x0, y0, x1, y1 = _shift_scene(cfg, scene_rgb, face.skin_mask, t_sec)

    flicker = 1.0
    if cfg.flicker_hz > 0:
        flicker += cfg.flicker_amplitude * np.sin(2 * np.pi * cfg.flicker_hz * t_sec)
    scene_rgb *= cfg.light_gain * flicker
    if cfg.noise_std > 0:
        scene_rgb += rng.normal(0.0, cfg.noise_std, scene_rgb.shape)

    image_bgr = np.clip(scene_rgb[..., ::-1], 0, 255).round().astype(np.uint8)
    if cfg.jpeg_quality is not None:
        image_bgr = _jpeg_roundtrip(image_bgr, cfg.jpeg_quality)
    return np.ascontiguousarray(image_bgr), (x0, y0, x1, y1)


def _shift_scene(
    cfg: SyntheticConfig, scene_rgb: np.ndarray, skin_mask: np.ndarray, t_sec: float
) -> tuple[int, int, int, int]:
    """Face mode motion: translate the whole image in place (edges replicated).
    Returns the bounding box of the (shifted) skin mask."""
    dx = cfg.motion_amplitude_px * np.sin(2 * np.pi * cfg.motion_hz * t_sec)
    dy = cfg.motion_amplitude_px * np.cos(2 * np.pi * cfg.motion_hz * t_sec)
    ys, xs = np.nonzero(skin_mask)
    box = (int(xs.min() + dx), int(ys.min() + dy), int(xs.max() + 1 + dx), int(ys.max() + 1 + dy))
    if cfg.motion_amplitude_px > 0:
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        size = (cfg.width, cfg.height)
        scene_rgb[:] = cv2.warpAffine(scene_rgb, m, size, borderMode=cv2.BORDER_REPLICATE)
    return box


def _jpeg_roundtrip(image_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def generate(cfg: SyntheticConfig) -> Iterator[SyntheticSample]:
    """Yield synthetic frames with ground truth. Deterministic for a given seed."""
    rng = np.random.default_rng(cfg.seed)
    t_all = frame_times(cfg, rng)
    p_all = pulse_waveform(t_all, cfg.hr_bpm, cfg.second_harmonic)
    face = load_face_scene(cfg)
    for index, (t_sec, pulse) in enumerate(zip(t_all, p_all, strict=True)):
        image, box = render_frame(cfg, float(t_sec), float(pulse), rng, face)
        frame = Frame(image_bgr=image, t_sec=float(t_sec), index=index)
        yield SyntheticSample(frame=frame, pulse=float(pulse), patch_xyxy=tuple(map(float, box)))


class SyntheticVideoSource(VideoSource):
    """In-memory synthetic source; usable anywhere a real ``VideoSource`` is."""

    def __init__(self, cfg: SyntheticConfig) -> None:
        self.cfg = cfg

    @property
    def nominal_fps(self) -> float:
        return self.cfg.fps

    def frames(self) -> Iterator[Frame]:
        for sample in generate(self.cfg):
            yield sample.frame


def write_synthetic_clip(cfg: SyntheticConfig, out_path: str | Path) -> Path:
    """Write a lossless video (FFV1 in .avi) plus a ground-truth sidecar.

    Sidecar ``<out>.gt.npz`` contains:
        t_sec (N,) float64      true timestamp of every written frame
        pulse (N,) float64      ground-truth pulse value per frame
        patch_xyxy (N, 4) int   skin patch box per frame
    Sidecar ``<out>.gt.json`` contains hr_bpm and the full synthetic config.

    FFV1 is lossless, so the only compression is the optional JPEG step, which
    the config controls explicitly. Returns the path of the ``.npz`` sidecar.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    writer = cv2.VideoWriter(str(out_path), fourcc, cfg.fps, (cfg.width, cfg.height))
    if not writer.isOpened():
        raise OSError(f"Could not open FFV1 writer for {out_path} (use a .avi extension)")
    t_list, p_list, box_list = [], [], []
    try:
        for sample in generate(cfg):
            writer.write(sample.frame.image_bgr)
            t_list.append(sample.frame.t_sec)
            p_list.append(sample.pulse)
            box_list.append(sample.patch_xyxy)
    finally:
        writer.release()

    gt_npz = out_path.with_suffix(".gt.npz")
    np.savez(
        gt_npz,
        t_sec=np.asarray(t_list),
        pulse=np.asarray(p_list),
        patch_xyxy=np.asarray(box_list, dtype=np.int32),
    )
    meta = {"hr_bpm": cfg.hr_bpm, "n_frames": len(t_list), "config": dataclasses.asdict(cfg)}
    out_path.with_suffix(".gt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _log.info("Wrote %s (%d frames, HR %.1f BPM) + sidecars", out_path, len(t_list), cfg.hr_bpm)
    return gt_npz


# ---------------------------------------------------------------------------
# Sanity check (NOT the pipeline's HR estimator; that is hr/spectrum.py in M1)
# ---------------------------------------------------------------------------


def patch_green_trace(images_bgr: list[np.ndarray], boxes_xyxy: np.ndarray) -> np.ndarray:
    """Mean green value inside the known patch box of every frame, shape (N,)."""
    values = []
    for image, (x0, y0, x1, y1) in zip(images_bgr, boxes_xyxy.astype(int), strict=True):
        values.append(image[y0:y1, x0:x1, 1].mean())
    return np.asarray(values, dtype=np.float64)


def dominant_hr_bpm(
    signal: np.ndarray, fs_hz: float, band_hz: tuple[float, float] = (0.7, 3.5)
) -> float:
    """Frequency of the strongest spectral peak inside ``band_hz``, in BPM.

    Removes the mean, applies a Hann window and zero-pads 8x so the FFT grid is
    fine enough (a 20 s clip has a raw resolution of 3 BPM). Used only to check
    that synthetic clips contain the HR they claim to.
    """
    x = (signal - signal.mean()) * np.hanning(signal.size)
    n_fft = 8 * int(2 ** np.ceil(np.log2(signal.size)))
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    freqs_hz = np.fft.rfftfreq(n_fft, d=1.0 / fs_hz)
    in_band = (freqs_hz >= band_hz[0]) & (freqs_hz <= band_hz[1])
    return float(60.0 * freqs_hz[in_band][np.argmax(power[in_band])])


def resample_uniform(t_sec: np.ndarray, values: np.ndarray, fs_hz: float) -> np.ndarray:
    """Linear resampling onto a uniform grid (sanity-check helper only;
    the pipeline's resampler with gap handling is signals/resample.py, M1)."""
    grid = np.arange(t_sec[0], t_sec[-1], 1.0 / fs_hz)
    return np.interp(grid, t_sec, values)
