"""Per-frame quality measures.

Stage: 1 (capture) -> supervisor.
Inputs: raw ``Frame``.
Outputs: ``FrameQuality``.
Constraints: C1 (low light), C4 (low quality video).

Why it exists:
    The supervisor needs to know when the image itself is the problem (too
    dark, too noisy, too compressed) so it can flag LOW_LIGHT / LOW_QUALITY
    instead of reporting a bad HR. Pass 1 measures mean luminance only; noise,
    blur and blockiness are extension points (pass 5) and stay None.
"""

from __future__ import annotations

import numpy as np

from facevitals.core.types import Frame, FrameQuality

# ITU-R BT.601 luma weights, in B, G, R order to match OpenCV images.
_LUMA_WEIGHTS_BGR = np.array([0.114, 0.587, 0.299])


def mean_luminance(image_bgr: np.ndarray) -> float:
    """Mean Rec. 601 luma of a BGR uint8 image, in 8-bit units (0-255).

    Luma is linear in the channels, so mean(luma) = weights . mean(channels);
    computing the three channel means first avoids building a full luma image.
    """
    channel_means = image_bgr.reshape(-1, 3).mean(axis=0)
    return float(channel_means @ _LUMA_WEIGHTS_BGR)


def assess_frame(frame: Frame) -> FrameQuality:
    """Compute the frame-quality record for one frame."""
    return FrameQuality(luminance=mean_luminance(frame.image_bgr))
