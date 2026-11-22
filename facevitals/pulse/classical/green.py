"""GREEN: the green channel alone (Verkruysse et al., 2008).

Why it works: haemoglobin absorbs green light much more strongly than red,
so blood-volume changes show up most in the green channel. Simplest baseline;
it has no protection against motion or illumination changes.

More blood -> more absorption -> LESS reflected green, so we negate it to
get a signal that rises with blood volume (PPG convention).
"""

from __future__ import annotations

import numpy as np

from facevitals.core.registry import TRACE_EXTRACTORS
from facevitals.pulse.classical.base import TracePulseExtractor, check_rgb


@TRACE_EXTRACTORS.register("green")
class GreenExtractor(TracePulseExtractor):
    name = "green"

    def extract(self, rgb: np.ndarray, fs_hz: float) -> np.ndarray:
        check_rgb(rgb)
        return -rgb[:, 1].astype(np.float64)
