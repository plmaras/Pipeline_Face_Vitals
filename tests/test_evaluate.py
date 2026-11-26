"""Dataset loader (on a fake workbook, no patient data), metrics, and the report."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from facevitals.config import REPO_ROOT, to_namespace
from facevitals.dataset import load_recordings
from facevitals.evaluate import add_subject_ita, metrics, write_report

ECFG = to_namespace(yaml.safe_load((REPO_ROOT / "configs/eval.yaml").read_text()))


def fake_workbook(path: Path) -> None:
    import pandas as pd

    rows = [
        ("S_N1_Resting", "a name", "Male", 69, "Dark ", "Resting", 104, "TB", "Resp/TB"),
        ("S_N1_Dim_Task1", "a name", "Male", 69, "Dark", "Task 1", 110, "TB", "Resp/TB"),
        ("S_N2_Resting", "b name", "Female", 30, "Medium Fair", "Resting", 74, "Palpitations", "ICU "),
    ]
    df = pd.DataFrame(rows, columns=["ID", "NAME", "GENDER", "AGE", "SKIN TONE", "PROTOCOL", "PR",
                                     "HEALTH ISSUES", "Ward"])  # fmt: skip
    df["Video Link"] = "https://example.invalid"
    df.to_excel(path, sheet_name="Normal", index=False)


def test_loader_cleans_rows_and_finds_videos(tmp_path):
    fake_workbook(tmp_path / "meta.xlsx")
    (tmp_path / "videos" / "day1").mkdir(parents=True)
    (tmp_path / "videos" / "day1" / "S_N2_Resting.MOV").write_bytes(b"")
    rows = load_recordings(tmp_path / "meta.xlsx", tmp_path / "videos", ECFG.dataset)
    assert [r["subject_id"] for r in rows] == ["S_N1", "S_N1", "S_N2"]
    assert [r["video"] is not None for r in rows] == [False, False, True]  # .MOV matched too
    assert rows[0]["skin_tone"] == "dark" and rows[0]["age_group"] == "60+"
    assert rows[1]["protocol"] == "Task1" and rows[1]["lighting"] == "dim"
    assert rows[2]["ward"] == "ICU" and rows[2]["health_flag"] is True
    assert not any("name" in str(v) for r in rows for v in r.values())  # NAME dropped


def test_metrics_known_values():
    m = metrics([70.0, 82.0, np.nan, 100.0], [72.0, 80.0, 90.0, 100.0])
    assert m["n"] == 3 and m["coverage_pct"] == pytest.approx(75.0)
    assert m["mae"] == pytest.approx(4 / 3) and m["rmse"] == pytest.approx(np.sqrt(8 / 3))
    assert m["bias"] == pytest.approx(0.0)


def test_report_end_to_end(tmp_path):
    rows = []
    for k, (ref, est) in enumerate([(70, 71), (80, 78), (90, 91), (65, None)]):
        rows.append({"rec_id": f"R{k}", "subject_id": f"S{k}", "status": "ok", "hr_ref_bpm": ref,
                     "hr_a_bpm": est, "hr_b_bpm": est, "hr_c_bpm": est, "ita_deg": 20.0 + k,
                     "lighting": "bright", "health_flag": False, "gender": "f", "age_group": "18-39",
                     "skin_tone": "fair", "protocol": "Resting", "ward": "X"})  # fmt: skip
    rows.append({"rec_id": "R9", "subject_id": "S9", "status": "no_video", "hr_ref_bpm": 60,
                 "lighting": "bright", "health_flag": False})  # fmt: skip
    add_subject_ita(rows, ECFG.report.well_lit)
    stamp = {"date": "today", "git": "test", "config_hash": "x", "methods": "pos"}
    md = write_report(rows, tmp_path, ECFG.report, stamp).read_text()
    assert "no video 1" in md and "| a_median | all | 3 | 75.00 | 1.33" in md
    for f in ("per_recording.csv", "summary.csv", "subgroups.csv", "bland_altman_a_median.png"):
        assert (tmp_path / f).is_file()
