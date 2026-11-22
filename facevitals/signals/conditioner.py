"""Signal conditioning as an ordered, configurable list of steps.

Stage: 6. Constraint: C1.
Inputs: ``TraceWindow`` with raw RGB traces. Outputs: dict ROI key -> (T, 3)
conditioned relative traces (zero mean, band-limited).

Why a list of steps: every step can be removed or reordered in config to
ablate it (Section 3, stage 6). Pass 2 inserts NLMS illumination removal and
pass 3 NLMS motion removal as new entries in ``STEPS``; they will read the
window's ``reference_traces``.

Default: [ratio_detrend, bandpass].
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import numpy as np

from facevitals.core.config import PluginConfig
from facevitals.core.types import TraceWindow
from facevitals.signals.bandpass import bandpass
from facevitals.signals.detrend import ratio_detrend

# name -> function(x (T, C), fs_hz, **params) -> (T, C)
STEPS: dict[str, Callable[..., np.ndarray]] = {
    "ratio_detrend": ratio_detrend,
    "bandpass": bandpass,
}


class Conditioner:
    def __init__(self, steps: list[PluginConfig]) -> None:
        for step in steps:
            if step.name not in STEPS:
                raise ValueError(f"Unknown conditioning step '{step.name}'. Known: {list(STEPS)}")
            # Fail at start-up (not mid-run) if params do not match the function.
            inspect.signature(STEPS[step.name]).bind(None, 1.0, **step.params)
        self.steps = steps

    def apply(self, window: TraceWindow) -> dict[str, np.ndarray]:
        out = {}
        for key, rgb in window.traces.items():
            x = rgb.astype(np.float64)
            for step in self.steps:
                x = STEPS[step.name](x, window.fs_hz, **step.params)
            out[key] = x
        return out
