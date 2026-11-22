"""Dataset loader interface for evaluation.

Stage: eval (R2). Datasets are registered in ``DATASETS`` and selected by config.

A loader lists ``Recording``s. Each recording knows how to open its video and
load its reference. Two reference modes (Section 6.1):

* ``waveform``: a continuous PPG/ECG waveform (UBFC-rPPG, PURE, ...). Reference
  HR is computed per window from the waveform's beats.
* ``scalar``: one pulse-rate value per recording (our clinical dataset).

Privacy: loaders read paths from ``configs/local_paths.yaml`` (never committed)
and must only expose anonymised IDs in ``rec_id`` / ``subject_id``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from facevitals.io.sources import VideoSource

ReferenceMode = Literal["waveform", "scalar"]


@dataclass(frozen=True, eq=False)
class ReferenceWaveform:
    t_sec: np.ndarray  # (N,) seconds, same origin as the video's first frame
    values: np.ndarray  # (N,) waveform samples
    kind: Literal["PPG", "ECG"]


@dataclass(frozen=True)
class ReferenceScalar:
    hr_bpm: float  # one value for the whole recording


@dataclass(frozen=True, eq=False)
class Recording:
    """One evaluation unit.

    Attributes:
        rec_id: anonymised recording ID (appears in reports).
        subject_id: anonymised subject ID (splits and bootstrap are by subject).
        open_source: callable returning a fresh ``VideoSource``; None if the
            video is missing (reported, never silently skipped).
        load_reference: callable returning the reference.
        metadata: subgroup columns (gender, age group, skin tone, lux, ...).
    """

    rec_id: str
    subject_id: str
    open_source: Callable[[], VideoSource] | None
    load_reference: Callable[[], ReferenceWaveform | ReferenceScalar]
    metadata: dict[str, Any] = field(default_factory=dict)


class DatasetLoader(ABC):
    name: str = ""
    reference_mode: ReferenceMode = "waveform"

    @abstractmethod
    def recordings(self) -> list[Recording]:
        """All recordings, in a deterministic order."""
