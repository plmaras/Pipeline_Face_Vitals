"""Our clinical dataset: an Excel sheet (one row per recording) + a folder of videos.

    rows = load_recordings(metadata_xlsx, videos_dir, settings)   # list of dicts

What happens to the sheet:
    * Only the configured sheet is read (default "Normal"). Identifying columns
      (NAME, Video Link) are dropped immediately and never reach reports.
    * subject_id comes from the recording ID: S_N12_Dim_Task2 -> S_N12. Results are
      grouped by subject, because recordings of one person are not independent.
    * lighting comes from the ID (Dim / Med / Bright, else "unspecified").
    * Spelling is cleaned: "Task 1" -> "Task1", "Dark " -> "dark", "ICU " -> "ICU".
    * health_flag: the HEALTH ISSUES text contains a keyword from the settings
      (arrhythmia, palpitations, ...): conditions where the pulse may not have one
      clear rhythm. Reported as a separate group, never dropped.
    * The video for recording X is the file named X.<ext> anywhere under videos_dir.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from types import SimpleNamespace

log = logging.getLogger("facevitals")


def load_recordings(metadata_path: str | Path, videos_dir: str | Path | None,
                    s: SimpleNamespace) -> list[dict]:  # fmt: skip
    """One dict per recording: rec_id, subject_id, video (Path or None), hr_ref_bpm, subgroups."""
    import pandas as pd

    df = pd.read_excel(metadata_path, sheet_name=s.sheet)
    df = df.drop(columns=[c for c in s.drop_columns if c in df.columns])
    c = s.columns
    missing = [col for col in vars(c).values() if col not in df.columns]
    if missing:
        raise ValueError(f"Sheet '{s.sheet}' has no columns {missing}; fix 'columns' in configs/eval.yaml")
    videos = find_videos(videos_dir, s.video_extensions) if videos_dir else {}

    rows = []
    for raw in df.to_dict("records"):
        rec_id = str(raw[c.id]).strip()
        subject = re.search(s.subject_regex, rec_id)
        if subject is None:
            raise ValueError(f"Recording ID '{rec_id}' does not match subject_regex")
        light = re.search(s.lighting_regex, rec_id)
        health = clean(raw[c.health])
        rows.append({
            "rec_id": rec_id,
            "subject_id": subject.group(1),
            "video": videos.get(rec_id),
            "hr_ref_bpm": float(raw[c.pr]),
            "gender": clean(raw[c.gender]),
            "age_group": age_group(float(raw[c.age]), s.age_edges, s.age_labels),
            "skin_tone": clean(raw[c.skin_tone]),
            "protocol": re.sub(r"\s+", "", str(raw[c.protocol])),
            "lighting": light.group(1).lower() if light else "unspecified",
            "ward": re.sub(r"[\s-]+", "-", str(raw[c.ward]).strip().upper()),
            "health_flag": any(k in health for k in s.health_flag_keywords),
        })  # fmt: skip

    ids = [r["rec_id"] for r in rows]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"Duplicate recording IDs in sheet '{s.sheet}': {dupes[:10]}")
    n_video = sum(r["video"] is not None for r in rows)
    log.info("%d recordings, %d subjects, %d with a video", len(rows),
             len({r["subject_id"] for r in rows}), n_video)  # fmt: skip
    return rows


def find_videos(videos_dir: str | Path, extensions: list[str]) -> dict[str, Path]:
    """{file name without extension: path} for every video under videos_dir."""
    videos_dir = Path(videos_dir)
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Videos folder not found: {videos_dir}")
    found: dict[str, Path] = {}
    for p in sorted(videos_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in extensions:
            if p.stem in found:
                raise ValueError(f"Two videos named '{p.stem}': {found[p.stem]} and {p}")
            found[p.stem] = p
    return found


def clean(text) -> str:
    """' Medium  Fair ' -> 'medium fair'."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def age_group(age: float, edges: list[float], labels: list[str]) -> str:
    for lo, hi, label in zip(edges[:-1], edges[1:], labels, strict=True):
        if lo <= age < hi:
            return label
    raise ValueError(f"Age {age} is outside the age bins {edges}")
