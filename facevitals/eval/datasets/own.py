"""Our clinical dataset (scalar mode): one device pulse-rate (PR) value per recording.

Stage: eval (R2). Section 6.2 of the build prompt.

Metadata: an Excel workbook (``PatientDetails_Normal.xlsx``), one row per
recording, one sheet per cohort. Videos: a directory where each video file is
named after the recording ID (e.g. ``S_N12_Dim_Task2.mp4``), searched recursively.

What this loader does with the sheet:
    * Reads ONLY the configured sheet (default "Normal"). The workbook also
      contains other sheets; they are never touched.
    * Drops identifying columns (NAME, Video Link) immediately after reading.
      They never reach a Recording, a log line or a report.
    * Subject ID from the recording ID via a regex (S_N12_Dim_Task2 -> S_N12).
      Splits and bootstrap are by subject, never by recording (hard rule 5).
    * Lighting level (Dim / Med / Bright) from the recording ID, as a subgroup.
    * Normalises spelling: "Task 1" -> "Task1", "Dark " -> "dark", "ICU " -> "ICU".
    * SKIN TONE: kept as the original label and as an ordinal 0-3
      (fair, medium fair, medium dark, dark). NOT converted to Fitzpatrick.
    * Age group bins from config (includes a 60+ bin).
    * Health-issue flag: case-insensitive keyword match (config) for conditions
      that can break the single-spectral-peak assumption (arrhythmia, AF,
      palpitations, ...). Flagged recordings are a separate subgroup and are
      also reported excluded; never dropped silently.
    * SpO2, BP-SYS, BP-DIA, TEMP are loaded and kept (labels for later rounds).

Fails loudly if IDs are duplicated or do not match the subject regex.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from facevitals.core.log import get_logger
from facevitals.core.registry import DATASETS
from facevitals.eval.datasets.base import DatasetLoader, Recording, ReferenceScalar
from facevitals.io.sources import VideoFileSource

_log = get_logger("eval")

DEFAULT_COLUMNS: dict[str, str] = {
    "id": "ID",
    "gender": "GENDER",
    "age": "AGE",
    "skin_tone": "SKIN TONE",
    "height_cm": "HT(cm)",
    "weight_kg": "WT(kg)",
    "protocol": "PROTOCOL",
    "spo2": "SpO2",
    "bp_sys": "BP-SYS",
    "bp_dia": "BP-DIA",
    "temp_f": "TEMP(F)",
    "pr": "PR",
    "health": "HEALTH ISSUES",
    "ward": "Ward",
}
DEFAULT_SKIN_TONE_ORDINAL: dict[str, int] = {
    "fair": 0,
    "medium fair": 1,
    "medium dark": 2,
    "dark": 3,
}
DEFAULT_HEALTH_KEYWORDS: tuple[str, ...] = (
    "arrhythm",
    "atrial fib",
    "palpitation",
    "palipitation",  # spelling used in the sheet
    "heart problem",
    "cardiac",
    "dcm",
    "lv dysfunction",
)


def normalise_label(text: Any) -> str:
    """Strip, lower-case and collapse inner whitespace: ' Medium  Fair ' -> 'medium fair'."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def age_group(age: float, edges: Sequence[float], labels: Sequence[str]) -> str:
    """Bin ``age`` with left-closed bins [edges[i], edges[i+1])."""
    for lo, hi, label in zip(edges[:-1], edges[1:], labels, strict=True):
        if lo <= age < hi:
            return label
    raise ValueError(f"Age {age} outside bins {list(edges)}")


@DATASETS.register("own_clinical")
class OwnClinicalLoader(DatasetLoader):
    name = "own_clinical"
    reference_mode = "scalar"

    def __init__(
        self,
        metadata_path: str,
        videos_dir: str | None = None,
        sheet: str = "Normal",
        columns: dict[str, str] | None = None,
        drop_columns: Sequence[str] = ("NAME", "Video Link"),
        subject_regex: str = r"^(S_N\d+)_",
        lighting_regex: str = r"_(Dim|Med|Bright)_",
        skin_tone_ordinal: dict[str, int] | None = None,
        age_edges: Sequence[float] = (0, 18, 40, 60, 200),
        age_labels: Sequence[str] = ("<18", "18-39", "40-59", "60+"),
        health_flag_keywords: Sequence[str] = DEFAULT_HEALTH_KEYWORDS,
        video_extensions: Sequence[str] = (".mp4", ".mov", ".avi", ".mkv"),
    ) -> None:
        self.metadata_path = Path(metadata_path)
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"Metadata workbook not found: {self.metadata_path}")
        self.videos_dir = Path(videos_dir) if videos_dir else None
        self.sheet = sheet
        self.columns = {**DEFAULT_COLUMNS, **(columns or {})}
        self.drop_columns = tuple(drop_columns)
        self.subject_re = re.compile(subject_regex)
        self.lighting_re = re.compile(lighting_regex)
        self.skin_tone_ordinal = skin_tone_ordinal or DEFAULT_SKIN_TONE_ORDINAL
        if len(age_labels) != len(age_edges) - 1:
            raise ValueError("age_labels must have one label per age bin")
        self.age_edges, self.age_labels = tuple(age_edges), tuple(age_labels)
        self.health_keywords = tuple(k.lower() for k in health_flag_keywords)
        self.video_extensions = {e.lower() for e in video_extensions}

    # ------------------------------------------------------------------ table
    def load_table(self) -> list[dict[str, Any]]:
        """Read the sheet, drop identifying columns, normalise, validate."""
        import pandas as pd  # eval-only dependency

        df = pd.read_excel(self.metadata_path, sheet_name=self.sheet)
        df = df.drop(columns=[c for c in self.drop_columns if c in df.columns])
        missing = [col for col in self.columns.values() if col not in df.columns]
        if missing:
            raise ValueError(
                f"Sheet '{self.sheet}' lacks columns {missing}; present: {list(df.columns)}. "
                f"Fix the 'columns' mapping in the eval config."
            )
        rows = [self._normalise_row(r) for r in df.to_dict("records")]
        self._validate(rows)
        return rows

    def _normalise_row(self, raw: dict[str, Any]) -> dict[str, Any]:
        c = self.columns
        rec_id = str(raw[c["id"]]).strip()
        m = self.subject_re.search(rec_id)
        if m is None:
            raise ValueError(f"Recording ID '{rec_id}' does not match subject_regex")
        tone = normalise_label(raw[c["skin_tone"]])
        if tone not in self.skin_tone_ordinal:
            raise ValueError(
                f"{rec_id}: unknown skin tone '{tone}'; known {list(self.skin_tone_ordinal)}"
            )
        light = self.lighting_re.search(rec_id)
        health_text = normalise_label(raw[c["health"]])
        return {
            "rec_id": rec_id,
            "subject_id": m.group(1),
            "gender": normalise_label(raw[c["gender"]]),
            "age": float(raw[c["age"]]),
            "age_group": age_group(float(raw[c["age"]]), self.age_edges, self.age_labels),
            "skin_tone": tone,
            "skin_tone_ordinal": self.skin_tone_ordinal[tone],
            "protocol": re.sub(r"\s+", "", str(raw[c["protocol"]])).strip(),
            "lighting": light.group(1).lower() if light else "unspecified",
            "ward": re.sub(r"[\s-]+", "-", str(raw[c["ward"]]).strip().upper()),
            "health_flag": any(k in health_text for k in self.health_keywords),
            "pr_bpm": float(raw[c["pr"]]),
            # Kept for later rounds; not used in Round 1.
            "spo2": raw[c["spo2"]],
            "bp_sys": raw[c["bp_sys"]],
            "bp_dia": raw[c["bp_dia"]],
            "temp_f": raw[c["temp_f"]],
            "height_cm": raw[c["height_cm"]],
            "weight_kg": raw[c["weight_kg"]],
        }

    def _validate(self, rows: list[dict[str, Any]]) -> None:
        ids = [r["rec_id"] for r in rows]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"Duplicate recording IDs in sheet '{self.sheet}': {dupes[:10]}")
        by_subject: dict[str, set[str]] = {}
        for r in rows:
            by_subject.setdefault(r["subject_id"], set()).add(r["skin_tone"])
        mixed = sorted(s for s, tones in by_subject.items() if len(tones) > 1)
        if mixed:
            _log.warning(
                "Skin tone differs between recordings of the same subject for %d subjects: %s "
                "(kept per recording; please check the sheet)", len(mixed), mixed,
            )  # fmt: skip

    # ------------------------------------------------------------------ recordings
    def recordings(self) -> list[Recording]:
        rows = self.load_table()
        videos = self._video_index()
        recs = []
        for r in rows:
            video = videos.get(r["rec_id"])
            meta = {k: v for k, v in r.items() if k not in ("rec_id", "subject_id", "pr_bpm")}
            recs.append(
                Recording(
                    rec_id=r["rec_id"],
                    subject_id=r["subject_id"],
                    open_source=(lambda v=video: VideoFileSource(v)) if video else None,
                    load_reference=lambda pr=r["pr_bpm"]: ReferenceScalar(pr),
                    metadata={"dataset": self.name, **meta},
                )
            )
        n_missing = sum(rec.open_source is None for rec in recs)
        if n_missing:
            _log.warning("%d of %d recordings have no video file", n_missing, len(recs))
        return recs

    def _video_index(self) -> dict[str, Path]:
        """Map file stem -> path for every video under videos_dir (recursive)."""
        if self.videos_dir is None:
            _log.warning("own_clinical: videos_dir not configured; metadata only")
            return {}
        if not self.videos_dir.is_dir():
            raise FileNotFoundError(f"Videos directory not found: {self.videos_dir}")
        index: dict[str, Path] = {}
        for p in self.videos_dir.rglob("*"):
            if p.suffix.lower() in self.video_extensions and p.is_file():
                if p.stem in index:
                    raise ValueError(f"Two videos named '{p.stem}': {index[p.stem]} and {p}")
                index[p.stem] = p
        return index
