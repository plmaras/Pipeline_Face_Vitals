"""Evaluation harness: metrics, reference HR, sync, loaders, and an end-to-end
report on fake datasets (synthetic video + synthetic reference, no patient data)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from facevitals.core.config import load_config
from facevitals.core.plugins import load_plugins
from facevitals.debug.synthetic import SyntheticVideoSource, pulse_waveform
from facevitals.eval.bland_altman import bland_altman_stats
from facevitals.eval.config import EvalConfig
from facevitals.eval.datasets.base import (
    DatasetLoader,
    Recording,
    ReferenceScalar,
    ReferenceWaveform,
)
from facevitals.eval.datasets.own import OwnClinicalLoader
from facevitals.eval.datasets.pure import PureLoader
from facevitals.eval.datasets.ubfc import read_ubfc_ground_truth
from facevitals.eval.metrics import mae, pearson_r, rmse, summary, within_tolerance_pct
from facevitals.eval.reference import BeatDetectionConfig, detect_beats, window_reference_hr
from facevitals.eval.report import write_dataset_report
from facevitals.eval.runner import evaluate_dataset
from facevitals.eval.sync import estimate_offset
from facevitals.runtime.offline import OfflineRunner
from tests.helpers import stub_components

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- metrics
def test_metrics_known_values() -> None:
    pred, ref = np.array([70.0, 82.0, np.nan, 100.0]), np.array([72.0, 80.0, 90.0, 100.0])
    assert mae(pred, ref) == pytest.approx(4 / 3)
    assert rmse(pred, ref) == pytest.approx(np.sqrt(8 / 3))
    assert pearson_r(pred, ref) > 0.95
    assert within_tolerance_pct(pred, ref, 1.0, 0.0) == pytest.approx(100 / 3)
    s = summary(pred, ref, 5.0, 10.0)
    assert s["n"] == 3 and s["coverage_pct"] == pytest.approx(75.0)


def test_bland_altman() -> None:
    ref = np.array([60.0, 70.0, 80.0, 90.0])
    st = bland_altman_stats(ref + np.array([1.0, 3.0, 1.0, 3.0]), ref)
    assert st["ba_bias_bpm"] == pytest.approx(2.0)
    sd = np.std([1, 3, 1, 3], ddof=1)
    assert st["ba_loa_high_bpm"] == pytest.approx(2 + 1.96 * sd)


# ----------------------------------------------------------------- reference + sync
def _ppg(hr_bpm: float, seconds: float, fs: float = 60.0, jitter: float = 0.0) -> ReferenceWaveform:
    rng = np.random.default_rng(1)
    t = np.arange(0, seconds, 1 / fs) + rng.normal(0, jitter, int(seconds * fs))
    t.sort()
    return ReferenceWaveform(
        t, pulse_waveform(t, hr_bpm, 0.25) + 0.05 * rng.standard_normal(t.size), "PPG"
    )


def test_reference_hr_from_ppg_peaks() -> None:
    cfg = BeatDetectionConfig()
    beats = detect_beats(_ppg(75.0, 30.0, jitter=0.002), cfg)
    assert window_reference_hr(beats, 5.0, 15.0, cfg) == pytest.approx(75.0, abs=0.5)
    assert window_reference_hr(beats, 5.0, 6.0, cfg) is None  # too few beats


def test_sync_recovers_known_offset() -> None:
    fs = 30.0
    rng = np.random.default_rng(2)
    t = np.arange(0, 30, 1 / fs)
    # Non-periodic, pulse-band signal so the lag is unambiguous.
    from facevitals.signals.bandpass import bandpass

    pulse = bandpass(rng.standard_normal(t.size), fs)
    true_offset = 0.4  # the reference lags the video by 0.4 s
    ref = ReferenceWaveform(t + true_offset, pulse, "PPG")
    offset, corr = estimate_offset(t, pulse, ref, fs, max_lag_sec=2.0)
    assert offset == pytest.approx(true_offset, abs=1 / fs) and corr > 0.9


# ----------------------------------------------------------------- loaders
def _fake_workbook(path: Path) -> None:
    import pandas as pd

    rows = [
        ("S_N1_Resting", "secret name", "Male", 69, "Dark ", "Resting", 104, "TB", "Resp/TB"),
        ("S_N1_Dim_Task1", "secret name", "Male", 69, "Dark", "Task 1", 110, "TB", "Resp/TB"),
        (
            "S_N2_Resting",
            "other name",
            "Female",
            30,
            "Medium Fair",
            "Resting",
            74,
            "Palpitations",
            "ICU ",
        ),
    ]
    df = pd.DataFrame(rows, columns=["ID", "NAME", "GENDER", "AGE", "SKIN TONE", "PROTOCOL", "PR",
                                     "HEALTH ISSUES", "Ward"])  # fmt: skip
    for col in ["HT(cm)", "WT(kg)", "SpO2", "BP-SYS", "BP-DIA", "TEMP(F)"]:
        df[col] = 1
    df["Video Link"] = "https://example.invalid/x"
    with pd.ExcelWriter(path) as xw:
        df.to_excel(xw, sheet_name="Normal", index=False)
        df.iloc[:1].to_excel(xw, sheet_name="Other", index=False)


def test_own_loader_normalises_and_drops_identifiers(tmp_path: Path) -> None:
    xlsx = tmp_path / "meta.xlsx"
    _fake_workbook(xlsx)
    videos = tmp_path / "videos" / "day1"
    videos.mkdir(parents=True)
    (videos / "S_N2_Resting.mp4").write_bytes(b"")
    loader = OwnClinicalLoader(str(xlsx), str(tmp_path / "videos"))
    rows = loader.load_table()
    assert [r["subject_id"] for r in rows] == ["S_N1", "S_N1", "S_N2"]
    assert all("NAME" not in r and "Video Link" not in r for r in rows)
    assert rows[0]["skin_tone"] == "dark" and rows[0]["skin_tone_ordinal"] == 3
    assert rows[1]["protocol"] == "Task1" and rows[1]["lighting"] == "dim"
    assert rows[2]["ward"] == "ICU" and rows[2]["health_flag"] is True
    assert rows[0]["age_group"] == "60+"
    recs = loader.recordings()
    assert [r.open_source is not None for r in recs] == [False, False, True]
    assert recs[0].load_reference() == ReferenceScalar(104.0)
    assert not any("name" in str(v) for r in recs for v in r.metadata.values())


def test_own_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    import pandas as pd

    xlsx = tmp_path / "meta.xlsx"
    _fake_workbook(xlsx)
    df = pd.read_excel(xlsx, sheet_name="Normal")
    df.loc[2, "ID"] = "S_N1_Resting"
    df.to_excel(xlsx, sheet_name="Normal", index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        OwnClinicalLoader(str(xlsx)).load_table()


def test_ubfc_ground_truth(tmp_path: Path) -> None:
    gt = tmp_path / "ground_truth.txt"
    gt.write_text("1 2 3\n70 70 70\n10.0 10.5 11.0\n")
    ref = read_ubfc_ground_truth(gt)
    np.testing.assert_allclose(ref.t_sec, [0.0, 0.5, 1.0])


def test_pure_loader_timestamps(tmp_path: Path) -> None:
    rec = tmp_path / "03-02"
    (rec / "03-02").mkdir(parents=True)
    t0 = 1_400_000_000_000_000_000
    for k in range(3):
        cv2.imwrite(
            str(rec / "03-02" / f"Image{t0 + k * 33_333_333}.png"), np.zeros((8, 8, 3), np.uint8)
        )
    pkg = [{"Timestamp": t0 + k * 16_666_667, "Value": {"waveform": k}} for k in range(6)]
    (rec / "03-02.json").write_text(json.dumps({"/FullPackage": pkg, "/Image": []}))
    (r,) = PureLoader(str(tmp_path)).recordings()
    assert r.subject_id == "03" and r.metadata["setup"] == "talking"
    with r.open_source() as src:
        t = [f.t_sec for f in src]
    np.testing.assert_allclose(t, [0, 0.033333333, 0.066666666], atol=1e-6)
    assert r.load_reference().t_sec[0] == 0.0


# ----------------------------------------------------------------- end to end
class FakeLoader(DatasetLoader):
    def __init__(self, mode: str, cfg) -> None:
        self.name, self.reference_mode, self.cfg = f"fake_{mode}", mode, cfg

    def recordings(self) -> list[Recording]:
        recs = []
        for k, hr in enumerate((62.0, 88.0)):
            syn = self.cfg.synthetic.__class__(
                **{**self.cfg.synthetic.__dict__, "hr_bpm": hr, "seed": k}
            )
            ref = (lambda h=hr: _ppg(h, 25.0)) if self.reference_mode == "waveform" else (
                lambda h=hr: ReferenceScalar(h))  # fmt: skip
            meta = {"dataset": self.name, "lighting": "bright", "gender": "f"}
            recs.append(
                Recording(f"R{k}", f"S{k}", lambda s=syn: SyntheticVideoSource(s), ref, meta)
            )
        recs.append(Recording("R_missing", "S9", None, lambda: ReferenceScalar(70.0), {}))
        return recs


@pytest.mark.parametrize("mode", ["waveform", "scalar"])
def test_evaluation_end_to_end(tmp_path: Path, mode: str) -> None:
    load_plugins()
    cfg = load_config(REPO / "configs/default.yaml",
                      {"synthetic": {"duration_sec": 25.0, "width": 96, "height": 72}})  # fmt: skip
    ecfg = EvalConfig()
    res = evaluate_dataset(
        FakeLoader(mode, cfg), OfflineRunner(cfg, stub_components(cfg)), cfg, ecfg
    )
    assert [s["status"] for s in res.status] == ["ok", "ok", "missing_video"]
    stamp = {"date": "today", "git": "test", "config_hash": "abc", "methods": "pos"}
    write_dataset_report(res, tmp_path, ecfg, ("gender", "ita_stratum"), stamp)
    for name in ["report.md", "status.csv", "summary.csv", "subgroups.csv"]:
        assert (tmp_path / name).is_file()
    md = (tmp_path / "report.md").read_text()
    assert "R_missing" in md and "missing_video" in md
    col = "hr_pred_bpm" if mode == "waveform" else "est_b_whole_clip_bpm"
    errs = [abs(r[col] - r["hr_ref_bpm"]) for r in res.rows
            if r.get(col) is not None and r["hr_ref_bpm"] is not None]  # fmt: skip
    assert errs and np.mean(errs) < 1.0
