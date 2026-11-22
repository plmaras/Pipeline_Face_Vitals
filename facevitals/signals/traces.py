"""Build a uniformly sampled ``TraceWindow`` from the trace buffer.

Stage: 5 (traces). Constraint: C4.
Inputs: ``TraceBuffer``, window end time. Outputs: ``WindowBuild``.

Per ROI:
    1. Take samples in [window start - max_gap, window end].
    2. Drop the ROI if it was invalid in too many frames (occlusion), or if
       resampling fails (gap too long / no coverage). The reason is recorded,
       never silently ignored.
    3. Resample the valid samples onto the uniform grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from facevitals.core.config import SignalsConfig
from facevitals.core.types import TraceWindow
from facevitals.signals.buffers import TraceBuffer
from facevitals.signals.resample import resample_to_grid, uniform_grid


@dataclass(frozen=True, eq=False)
class WindowBuild:
    window: TraceWindow
    dropped: dict[str, str] = field(default_factory=dict)  # ROI key -> reason
    mean_pixels: dict[str, float] = field(default_factory=dict)  # kept ROI -> mean skin pixels
    valid_fraction: dict[str, float] = field(default_factory=dict)  # every ROI seen


def build_window(
    buffer: TraceBuffer, t_end_sec: float, cfg: SignalsConfig, window_sec: float | None = None
) -> WindowBuild:
    """Resample every ROI onto the grid ending at ``t_end_sec``.

    ``window_sec`` overrides ``cfg.window_sec`` (used for whole-clip analysis).
    """
    window_sec = cfg.window_sec if window_sec is None else window_sec
    grid = uniform_grid(t_end_sec, window_sec, cfg.fs_hz)
    traces, gaps, dropped, mean_px, valid_frac = {}, np.zeros(grid.shape[0], bool), {}, {}, {}
    for key in buffer.roi_keys():
        s = buffer.series(key, grid[0] - cfg.max_gap_sec, t_end_sec + cfg.gap_mark_sec)
        in_window = (s.t_sec >= grid[0]) & (s.t_sec <= t_end_sec)
        frac = float(s.valid[in_window].mean()) if in_window.any() else 0.0
        valid_frac[key] = frac
        if 1.0 - frac > cfg.max_invalid_fraction:
            dropped[key] = f"invalid in {100 * (1 - frac):.0f}% of frames"
            continue
        res = resample_to_grid(s.t_sec, s.rgb, s.valid, grid, cfg.gap_mark_sec, cfg.max_gap_sec)
        if not res.ok:
            dropped[key] = res.reason
            continue
        traces[key] = res.values.astype(np.float32)
        gaps |= res.gap_mask
        mean_px[key] = float(s.n_pixels[s.valid].mean())
    window = TraceWindow(t_sec=grid, fs_hz=cfg.fs_hz, traces=traces, gaps_mask=gaps)
    return WindowBuild(window, dropped, mean_px, valid_frac)
