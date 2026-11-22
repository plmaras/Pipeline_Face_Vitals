"""UBFC-rPPG loader (DATASET_2, "realistic" set). Waveform mode, PPG reference.

Layout expected (Bobbia et al., 2019):
    <root>/subject<N>/vid.avi
    <root>/subject<N>/ground_truth.txt   line 1: PPG waveform, line 2: HR (device),
                                         line 3: timestamps in seconds
Each subject has one recording, so subject_id == rec_id.
DATASET_1 (``gtdump.xmp``) is not supported yet.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from facevitals.core.log import get_logger
from facevitals.core.registry import DATASETS
from facevitals.eval.datasets.base import DatasetLoader, Recording, ReferenceWaveform
from facevitals.io.sources import VideoFileSource

_log = get_logger("eval")


def read_ubfc_ground_truth(path: Path) -> ReferenceWaveform:
    lines = path.read_text().strip().splitlines()
    if len(lines) < 3:
        raise ValueError(f"{path}: expected 3 lines (PPG, HR, timestamps), got {len(lines)}")
    ppg = np.array(lines[0].split(), dtype=np.float64)
    t = np.array(lines[2].split(), dtype=np.float64)
    if ppg.shape != t.shape:
        raise ValueError(f"{path}: PPG and timestamps differ in length")
    return ReferenceWaveform(t - t[0], ppg, "PPG")


@DATASETS.register("ubfc_rppg")
class UbfcRppgLoader(DatasetLoader):
    name = "ubfc_rppg"
    reference_mode = "waveform"

    def __init__(self, root: str) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"UBFC-rPPG root not found: {self.root}")

    def recordings(self) -> list[Recording]:
        dirs = [
            d for d in self.root.iterdir() if d.is_dir() and re.fullmatch(r"subject\d+", d.name)
        ]
        dirs.sort(key=lambda d: int(d.name.removeprefix("subject")))
        recs = []
        for d in dirs:
            video, gt = d / "vid.avi", d / "ground_truth.txt"
            if not gt.is_file():
                _log.warning("UBFC %s: no ground_truth.txt, skipped", d.name)
                continue
            recs.append(
                Recording(
                    rec_id=d.name,
                    subject_id=d.name,
                    open_source=(lambda v=video: VideoFileSource(v)) if video.is_file() else None,
                    load_reference=lambda g=gt: read_ubfc_ground_truth(g),
                    metadata={"dataset": self.name},
                )
            )
        return recs
