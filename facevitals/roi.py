"""Skin regions (ROIs): landmarks -> mean RGB of the skin pixels in each region.

Rules:
    * Means come from the RAW frame. Never brighten/denoise the pixels we
      measure: the pulse is a < 1 % colour change and enhancement destroys it.
    * Only skin pixels (YCrCb mask) inside the polygon are averaged.
    * An ROI with too little skin (face mask, beard, hair, out of frame) is
      marked invalid, not just down-weighted.

ROI polygons use MediaPipe landmark indices. "left"/"right" = the SUBJECT's
left/right (in a normal, non-mirrored video the left cheek is on the image's right).
Edit the polygons here; nothing else needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

ROI_POLYGONS: dict[str, tuple[int, ...]] = {
    # Middle of the forehead: hairline points down to just above the eyebrows.
    "forehead": (109, 10, 338, 297, 299, 337, 151, 108, 69, 67),
    "right_cheek": (116, 117, 118, 101, 36, 205, 187, 147, 123),
    "left_cheek": (345, 346, 347, 330, 266, 425, 411, 376, 352),
    # Under-eye strips between MediaPipe's EyeLower2 and EyeLower3 contours:
    # the eye itself (blinks, lashes) is excluded. Fallback when the lower face is masked.
    "right_periocular": (226, 31, 228, 229, 230, 231, 232, 233, 244,
                         245, 128, 121, 120, 119, 118, 117, 111, 143),
    "left_periocular": (464, 453, 452, 451, 450, 449, 448, 261, 446,
                        372, 340, 346, 347, 348, 349, 350, 357, 465),
}  # fmt: skip

SHORT_NAMES = {"forehead": "F", "left_cheek": "LC", "right_cheek": "RC",
               "left_periocular": "LP", "right_periocular": "RP", "face": "FACE"}  # fmt: skip


@dataclass
class RoiSample:
    mean_rgb: np.ndarray  # (3,) R, G, B mean of skin pixels (NaN if none)
    n_pixels: int  # skin pixels averaged
    skin_fraction: float  # skin pixels / pixels inside the polygon
    valid: bool


def skin_mask(image_bgr: np.ndarray, cfg: SimpleNamespace) -> np.ndarray:
    """(H, W) bool. YCrCb box (Chai & Ngan 1999): skin chroma (Cr, Cb) is compact and
    mostly independent of brightness. Very dark and nearly saturated pixels are dropped."""
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([cfg.y_min, cfg.cr_range[0], cfg.cb_range[0]], np.uint8)
    upper = np.array([255, cfg.cr_range[1], cfg.cb_range[1]], np.uint8)
    return (cv2.inRange(ycrcb, lower, upper) > 0) & (image_bgr.max(axis=2) < cfg.max_channel)


def measure_rois(
    image_bgr: np.ndarray, landmarks: np.ndarray | None, cfg: SimpleNamespace
) -> tuple[dict[str, RoiSample], np.ndarray]:
    """Returns ({roi name: RoiSample}, skin pixels (N, 3) BGR of the valid ROIs for ITA)."""
    samples, skin_pixels = {}, []
    for name in cfg.names:
        if landmarks is None:
            samples[name] = RoiSample(np.full(3, np.nan), 0, 0.0, False)
            continue
        poly = landmarks[list(ROI_POLYGONS[name])].round().astype(np.int32)
        samples[name], pixels = _measure_polygon(image_bgr, poly, cfg)
        if samples[name].valid:
            skin_pixels.append(pixels)
    pixels = np.concatenate(skin_pixels) if skin_pixels else np.empty((0, 3), np.uint8)
    return samples, pixels


def _measure_polygon(image_bgr: np.ndarray, poly: np.ndarray, cfg: SimpleNamespace):
    """Works on the polygon's bounding box only, so cost does not grow with frame size."""
    h, w = image_bgr.shape[:2]
    x0, y0 = np.clip(poly.min(axis=0), 0, [w, h])
    x1, y1 = np.clip(poly.max(axis=0) + 1, 0, [w, h])
    empty = RoiSample(np.full(3, np.nan), 0, 0.0, False), np.empty((0, 3), np.uint8)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return empty
    patch = image_bgr[y0:y1, x0:x1]
    inside = np.zeros(patch.shape[:2], np.uint8)
    cv2.fillPoly(inside, [poly - [x0, y0]], 1)
    inside = inside.astype(bool)
    if not inside.any():
        return empty
    pixels = patch[inside & skin_mask(patch, cfg)]  # (N, 3) BGR
    fraction = len(pixels) / inside.sum()
    valid = fraction >= cfg.min_skin_fraction and len(pixels) >= cfg.min_pixels
    mean_rgb = pixels.mean(axis=0)[::-1] if len(pixels) else np.full(3, np.nan)
    return RoiSample(mean_rgb.astype(np.float64), len(pixels), float(fraction), valid), pixels


# ---------------------------------------------------------------- skin tone (ITA)
ITA_THRESHOLDS = (55.0, 41.0, 28.0, 10.0, -30.0)  # degrees, lower bounds of I..V
ITA_STRATA = ("I", "II", "III", "IV", "V", "VI")


def ita_from_pixels(pixels_bgr: np.ndarray) -> float | None:
    """Individual Typology Angle, ITA = atan((L* - 50) / b*) in degrees, from the median
    L* and b* of skin pixels. Higher = lighter skin. OpenCV's float Lab conversion applies
    the sRGB gamma like MATLAB rgb2lab."""
    if len(pixels_bgr) == 0:
        return None
    lab = cv2.cvtColor(pixels_bgr.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    lab = lab.reshape(-1, 3)
    return float(np.degrees(np.arctan2(np.median(lab[:, 0]) - 50.0, np.median(lab[:, 2]))))


def ita_stratum(ita: float | None) -> str:
    """ITA -> Fitzpatrick-like group I (lightest) .. VI (darkest)."""
    if ita is None:
        return "unknown"
    for label, bound in zip(ITA_STRATA, ITA_THRESHOLDS, strict=False):
        if ita > bound:
            return label
    return ITA_STRATA[-1]
