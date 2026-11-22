"""Individual Typology Angle (ITA), an objective skin-tone measure.

Stage: 4 (regions) / eval. Constraints: C2, R3.

    ITA = arctan((L* - 50) / b*) * 180 / pi        (degrees)

computed in CIELAB from skin pixels. Higher ITA = lighter skin. We use
OpenCV's sRGB -> Lab conversion (float input), which applies the sRGB gamma
like MATLAB's ``rgb2lab`` (verified: sRGB grey 128 -> L* = 53.58).

Caveat (Section 6.4): ITA depends on lighting and white balance. Compute it on
the well-lit (baseline) version of a clip only.
"""

from __future__ import annotations

import cv2
import numpy as np

# Standard ITA strata (Chardon et al. 1991; Del Bino & Bernerd 2013),
# mapped to Fitzpatrick-like groups I..VI for reporting. Lower bounds, degrees.
DEFAULT_ITA_THRESHOLDS_DEG: tuple[float, ...] = (55.0, 41.0, 28.0, 10.0, -30.0)
ITA_STRATA: tuple[str, ...] = ("I", "II", "III", "IV", "V", "VI")


def ita_deg(lab_l: float, lab_b: float) -> float:
    """ITA in degrees from L* (0-100) and b*. Uses arctan2 so b* = 0 is safe."""
    return float(np.degrees(np.arctan2(lab_l - 50.0, lab_b)))


def ita_from_pixels(pixels_bgr: np.ndarray) -> float | None:
    """Median-based ITA of (N, 3) uint8 BGR skin pixels; None if no pixels.

    Medians of L* and b* are robust to the few non-skin pixels the mask lets through.
    """
    if pixels_bgr.shape[0] == 0:
        return None
    lab = cv2.cvtColor(pixels_bgr.reshape(-1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab = lab.reshape(-1, 3)
    return ita_deg(float(np.median(lab[:, 0])), float(np.median(lab[:, 2])))


def ita_stratum(ita: float, thresholds_deg: tuple[float, ...] = DEFAULT_ITA_THRESHOLDS_DEG) -> str:
    """Map an ITA value to stratum I..VI. ``thresholds_deg`` are descending lower bounds."""
    for label, bound in zip(ITA_STRATA, thresholds_deg, strict=False):
        if ita > bound:
            return label
    return ITA_STRATA[len(thresholds_deg)]
