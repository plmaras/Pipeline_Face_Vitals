"""Deep models and training on synthetic data (no downloads, no patient data)."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from facevitals.config import REPO_ROOT, load_config, to_namespace  # noqa: E402
from facevitals.deep import DeepModel, FaceCropper, chunk_starts, frames_on_grid, preprocess  # noqa: E402
from facevitals.synthetic import synthetic_frames  # noqa: E402
from facevitals.train import spectral_hr_loss, split_by_subject, train, valid_starts  # noqa: E402

WEIGHTS = REPO_ROOT / "models/deep/UBFC-rPPG_EfficientPhys.pth"


def test_chunks_cover_everything():
    assert chunk_starts(300, 180) == [0, 120]
    assert chunk_starts(300, 128) == [0, 128, 172]
    assert chunk_starts(100, 128) == [0]


def test_preprocess_shapes_and_scale():
    clip = np.random.default_rng(0).integers(0, 255, (20, 72, 72, 3), dtype=np.uint8)
    for kind in ("standardized", "diffnormalized"):
        x = preprocess(clip, kind)
        assert x.shape == (20, 3, 72, 72) and abs(x.std() - 1) < 0.1


def test_crop_is_stable_for_small_moves():
    img = np.zeros((480, 640, 3), np.uint8)
    cropper = FaceCropper(1.5, 0.02, 72)
    cropper.crop(img, (300, 200, 400, 320))
    first = cropper.box
    cropper.crop(img, (301, 201, 401, 321))  # 1 pixel: below the 2 % tolerance
    assert cropper.box == first
    cropper.crop(img, (330, 200, 430, 320))  # 30 pixels: the crop follows
    assert cropper.box != first


def test_frames_on_grid_nearest_and_gaps():
    t = np.arange(0, 5, 1 / 30)
    frames = np.arange(len(t))[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
    clip, _ = frames_on_grid(t, frames, t[10:40] + 0.004, max_gap_sec=0.5)
    assert (clip[:, 0, 0, 0] == np.arange(10, 40)).all()
    keep = np.r_[0:50, 80:150]  # 1 s missing
    clip, reason = frames_on_grid(t[keep], frames[keep], t[30:120], max_gap_sec=0.5)
    assert clip is None and "gap" in reason


@pytest.mark.parametrize("name", ["efficientphys", "physnet"])
def test_models_run(name):
    model = DeepModel(name, None, "cpu")  # random weights: only shapes are checked
    clip = np.random.default_rng(1).integers(0, 255, (300, 72, 72, 3), dtype=np.uint8)
    assert model.predict(clip).shape == (300,)


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="pretrained weights not downloaded")
def test_pretrained_weights_load():
    DeepModel("efficientphys", WEIGHTS, "cpu")


def test_spectral_loss_prefers_true_hr():
    t = torch.arange(300) / 30
    pulse = torch.sin(2 * torch.pi * 1.2 * t)[None]  # 72 BPM
    right, hr = spectral_hr_loss(pulse, torch.tensor([72.0]), 30)
    wrong, _ = spectral_hr_loss(pulse, torch.tensor([100.0]), 30)
    assert hr.item() == 72 and right < wrong


def test_split_keeps_subjects_apart():
    rows = [{"rec_id": f"S{s}_R{r}", "subject_id": f"S{s}"} for s in range(20) for r in range(3)]
    split = split_by_subject(rows, 0.15, 0.2, seed=0)
    subj = {k: {r.split("_")[0] for r in v} for k, v in split.items()}
    assert not (subj["train"] & subj["test"]) and not (subj["train"] & subj["val"])
    assert sum(len(v) for v in split.values()) == 60


def test_valid_starts():
    valid = np.ones(20, bool)
    valid[8] = False
    assert list(valid_starts(valid, 5)) == [0, 1, 2, 3, 9, 10, 11, 12, 13, 14, 15]


def test_training_runs_and_checkpoint_loads(tmp_path: Path):
    files = []
    for k, hr in enumerate((65.0, 85.0, 75.0)):
        crops = np.array([f for f, _ in synthetic_frames(hr, seconds=4, width=72, height=72, seed=k)])
        crops = crops[..., ::-1]  # RGB
        files.append(tmp_path / f"r{k}.npz")
        np.savez(files[-1], crops=crops, valid=np.ones(len(crops), bool), hr_ref_bpm=hr)
    tcfg = to_namespace({
        "model": "efficientphys", "init_weights": None, "device": "cpu", "clip_sec": 2.0,
        "clips_per_video": 2, "epochs": 2, "batch_size": 2, "lr": 1e-4, "weight_decay": 0.0,
        "flip": True, "loss": {"bpm_range": [40, 180], "sigma_bpm": 3.0},
    })  # fmt: skip
    best = train(tcfg, load_config(), {"train": files[:2], "val": files[2:]}, tmp_path)
    assert best.is_file() and len((tmp_path / "log.csv").read_text().splitlines()) == 3
    DeepModel("efficientphys", best, "cpu")  # our checkpoints load like pretrained ones


def test_pipeline_with_deep_model_adds_face_candidate():
    from facevitals.pipeline import Pipeline, process_video
    from tests.test_pipeline import StandInFace, patch_rois

    cfg = load_config(overrides={"deep": {"models": [{"name": "efficientphys"}], "device": "cpu"}})
    pipe = Pipeline(cfg, face=StandInFace(), roi_fn=patch_rois())
    frames = synthetic_frames(hr_bpm=72.0, seconds=12, width=96, height=72)
    res = process_video(None, cfg, pipeline=pipe, frames=frames)
    methods = {(c["method"], c["roi"]) for w in res.windows for c in w["candidates"]}
    assert ("efficientphys", "face") in methods
    assert abs(res.hr_median_bpm - 72.0) < 1.0  # POS etc. still carry it with an untrained model
