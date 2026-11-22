"""PURE loader (Stricker et al., 2014). Waveform mode, PPG reference (pulse oximeter).

Layout expected:
    <root>/<SS-TT>/<SS-TT>.json       ("/FullPackage": PPG samples, "/Image": frame times)
    <root>/<SS-TT>/<SS-TT>/Image<ns>.png   (or the PNGs directly in <root>/<SS-TT>/)
SS = subject (01-10), TT = setup (01 steady, 02 talking, 03 slow translation,
04 fast translation, 05 small rotation, 06 medium rotation). All timestamps are
in nanoseconds on one clock; we shift them so the first video frame is t = 0.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from facevitals.core.registry import DATASETS
from facevitals.eval.datasets.base import DatasetLoader, Recording, ReferenceWaveform
from facevitals.io.sources import ImageSequenceSource

PURE_SETUPS = {
    "01": "steady",
    "02": "talking",
    "03": "slow_translation",
    "04": "fast_translation",
    "05": "small_rotation",
    "06": "medium_rotation",
}
_IMAGE_RE = re.compile(r"Image(\d+)\.png$")


def pure_images(rec_dir: Path) -> tuple[list[Path], list[int]]:
    """Image paths and their nanosecond timestamps (from the file names)."""
    paths = sorted(rec_dir.rglob("Image*.png"))
    stamps = []
    for p in paths:
        m = _IMAGE_RE.search(p.name)
        if m is None:
            raise ValueError(f"Unexpected PURE image name: {p.name}")
        stamps.append(int(m.group(1)))
    return paths, stamps


def read_pure_reference(json_path: Path, t0_ns: int) -> ReferenceWaveform:
    data = json.loads(json_path.read_text())
    pkg = data["/FullPackage"]
    t = np.array([(p["Timestamp"] - t0_ns) / 1e9 for p in pkg])
    v = np.array([p["Value"]["waveform"] for p in pkg], dtype=np.float64)
    order = np.argsort(t)
    return ReferenceWaveform(t[order], v[order], "PPG")


@DATASETS.register("pure")
class PureLoader(DatasetLoader):
    name = "pure"
    reference_mode = "waveform"

    def __init__(self, root: str) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"PURE root not found: {self.root}")

    def recordings(self) -> list[Recording]:
        recs = []
        for d in sorted(p for p in self.root.iterdir() if re.fullmatch(r"\d\d-\d\d", p.name)):
            json_path = d / f"{d.name}.json"
            if not json_path.is_file():
                json_path = self.root / f"{d.name}.json"
            subject, setup = d.name.split("-")
            recs.append(
                Recording(
                    rec_id=d.name,
                    subject_id=subject,
                    open_source=lambda d=d: ImageSequenceSource(*_paths_and_seconds(d)),
                    load_reference=lambda d=d, j=json_path: read_pure_reference(
                        j, min(pure_images(d)[1])
                    ),
                    metadata={"dataset": self.name, "setup": PURE_SETUPS.get(setup, setup)},
                )
            )
        return recs


def _paths_and_seconds(rec_dir: Path) -> tuple[list[Path], list[float]]:
    paths, stamps = pure_images(rec_dir)
    return paths, [s / 1e9 for s in stamps]
