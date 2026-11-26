"""Fine-tune a deep rPPG model on our clinical videos (only a device PR value per video).

Steps (scripts/train.py runs them all):
    1. cache_face_crops   every video -> face crops on a uniform 30 fps grid, saved once
    2. split_by_subject   train / val / test SUBJECTS (a person never appears in two parts)
    3. ClipDataset        random 10 s clips from the training videos, label = device PR
    4. spectral_hr_loss   the clip's pulse spectrum should peak at the PR (see below)
    5. train              epochs; keeps the checkpoint with the lowest validation MAE

Why a spectral loss: rPPG networks are usually trained against a pulse WAVEFORM from a
finger sensor. Our dataset only has one PR number per video, so we train on what we have:
turn the predicted pulse into a power spectrum over 40-180 BPM, normalise it to sum to 1,
and compare it (cross-entropy) with a narrow Gaussian centred on the PR. Minimising this
puts the pulse's power at the right heart rate (same idea as PhysFormer's frequency loss).
This assumes the HR is roughly constant over the video, which holds for resting recordings.
"""

from __future__ import annotations

import csv
import json
import logging
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from facevitals.deep import MODEL_SPECS, DeepModel, FaceCropper, preprocess
from facevitals.face import FaceTracker
from facevitals.video import read_video

log = logging.getLogger("facevitals")


# ---------------------------------------------------------------- 1. face crops
def cache_face_crops(row: dict, cfg: SimpleNamespace, cache_dir: Path, face: FaceTracker) -> Path:
    """Face crops of one video on a uniform grid -> <cache_dir>/<rec_id>.npz (skipped if present).

    Saved arrays: crops (T, 72, 72, 3) uint8 RGB, valid (T,) bool (a face was seen within
    0.25 s of that grid time), plus hr_ref_bpm. Uses the same cropper as the pipeline, so
    training and inference see identical inputs."""
    path = cache_dir / f"{row['rec_id']}.npz"
    if path.is_file():
        return path
    d = cfg.deep
    face.reset()
    cropper = FaceCropper(d.box_scale, d.box_move_tolerance, d.crop_size)
    t_list, crops = [], []
    for image, t in read_video(row["video"]):
        result = face.step(image, t, with_landmarks=False)
        if result.reset:
            cropper.reset()
        if result.locked:
            t_list.append(t)
            crops.append(cropper.crop(image, result.box))
    if len(t_list) < 2:
        raise RuntimeError(f"{row['rec_id']}: no face found")
    t = np.asarray(t_list)
    grid = np.arange(t[0], t[-1], 1 / cfg.signals.fs_hz)
    idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    idx = np.where((idx > 0) & (np.abs(t[idx - 1] - grid) < np.abs(t[idx] - grid)), idx - 1, idx)
    valid = np.abs(t[idx] - grid) <= 0.25
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, crops=np.asarray(crops)[idx], valid=valid, hr_ref_bpm=row["hr_ref_bpm"])
    return path


# ---------------------------------------------------------------- 2. split
def split_by_subject(rows: list[dict], val_fraction: float, test_fraction: float, seed: int) -> dict:
    """{'train': [rec_id...], 'val': [...], 'test': [...]} with whole subjects in each part."""
    subjects = sorted({r["subject_id"] for r in rows})
    random.Random(seed).shuffle(subjects)
    n_test = max(1, round(test_fraction * len(subjects)))
    n_val = max(1, round(val_fraction * len(subjects)))
    parts = {"test": set(subjects[:n_test]), "val": set(subjects[n_test : n_test + n_val])}
    part_of = {s: next((p for p, ss in parts.items() if s in ss), "train") for s in subjects}
    split = {"train": [], "val": [], "test": []}
    for r in rows:
        split[part_of[r["subject_id"]]].append(r["rec_id"])
    return split


# ---------------------------------------------------------------- 3. data
def valid_starts(valid: np.ndarray, length: int) -> np.ndarray:
    """Start indices of clips of `length` frames that are valid everywhere."""
    if len(valid) < length:
        return np.empty(0, int)
    bad = np.concatenate([[0], np.cumsum(~valid)])
    return np.flatnonzero(bad[length:] - bad[:-length] == 0)


class ClipDataset:
    """Random clips (a torch-style dataset: len() and [i]). Re-draw clips with .resample()."""

    def __init__(self, files: list[Path], clip_frames: int, clips_per_video: int, input_type: str,
                 flip: bool, seed: int = 0):  # fmt: skip
        self.data = [np.load(f) for f in files]
        self.clip_frames, self.per_video = clip_frames, clips_per_video
        self.input_type, self.flip = input_type, flip
        self.rng = np.random.default_rng(seed)
        self.starts = [valid_starts(d["valid"], clip_frames) for d in self.data]
        self.resample()

    def resample(self) -> None:
        self.items = [(k, int(self.rng.choice(s))) for k, s in enumerate(self.starts) if len(s)
                      for _ in range(self.per_video)]  # fmt: skip

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.float32]:
        k, s = self.items[i]
        clip = self.data[k]["crops"][s : s + self.clip_frames]
        if self.flip and self.rng.random() < 0.5:
            clip = clip[:, :, ::-1]
        return preprocess(clip, self.input_type), np.float32(self.data[k]["hr_ref_bpm"])


# ---------------------------------------------------------------- 4. loss
def spectral_hr_loss(pulse, hr_bpm, fs_hz: float, bpm_range=(40, 180), sigma_bpm: float = 3.0):
    """pulse (B, T) torch, hr_bpm (B,) -> (loss, predicted HR (B,)). See module docstring."""
    import torch

    bpm = torch.arange(bpm_range[0], bpm_range[1] + 1, 1.0, device=pulse.device)
    t = torch.arange(pulse.shape[1], device=pulse.device) / fs_hz
    x = (pulse - pulse.mean(dim=1, keepdim=True)) * torch.hann_window(pulse.shape[1], device=pulse.device)
    phase = 2 * torch.pi * (bpm[:, None] / 60.0) * t[None, :]  # (F, T): one row per BPM value
    power = (x @ torch.cos(phase).T) ** 2 + (x @ torch.sin(phase).T) ** 2  # (B, F)
    p = power / (power.sum(dim=1, keepdim=True) + 1e-12)
    target = torch.exp(-0.5 * ((bpm[None, :] - hr_bpm[:, None]) / sigma_bpm) ** 2)
    target = target / target.sum(dim=1, keepdim=True)
    loss = -(target * torch.log(p + 1e-12)).sum(dim=1).mean()
    return loss, bpm[power.argmax(dim=1)]


# ---------------------------------------------------------------- 5. training
def predict_recording_hr(model: DeepModel, crops: np.ndarray, valid: np.ndarray, clip_frames: int,
                         fs_hz: float, bpm_range) -> float | None:  # fmt: skip
    """Median HR over non-overlapping valid clips of one video (used for validation)."""
    import torch

    hrs = []
    starts = valid_starts(valid, clip_frames)
    for s in starts[::clip_frames]:  # non-overlapping clips
        pulse = torch.from_numpy(model.predict(crops[s : s + clip_frames]).astype(np.float32))[None]
        _, hr = spectral_hr_loss(pulse, torch.zeros(1), fs_hz, bpm_range)
        hrs.append(float(hr[0]))
    return float(np.median(hrs)) if hrs else None


def train(tcfg: SimpleNamespace, cfg: SimpleNamespace, files: dict[str, list[Path]], run_dir: Path) -> Path:
    """files: {'train': [npz...], 'val': [npz...]}. Returns the path of the best checkpoint."""
    import torch

    spec = MODEL_SPECS[tcfg.model]
    model = DeepModel(tcfg.model, tcfg.init_weights, tcfg.device)
    clip_frames = int(round(tcfg.clip_sec * spec.fs_hz))
    data = ClipDataset(files["train"], clip_frames, tcfg.clips_per_video, spec.input_type, tcfg.flip)
    if len(data) == 0:
        raise RuntimeError("No training clips: videos too short or no face found")
    val = [np.load(f) for f in files["val"]]
    opt = torch.optim.AdamW(model.net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    loss_args = dict(fs_hz=spec.fs_hz, bpm_range=tcfg.loss.bpm_range, sigma_bpm=tcfg.loss.sigma_bpm)
    log.info("Training %s on %s: %d videos (%d clips/epoch), %d validation videos", tcfg.model,
             model.device, len(files["train"]), len(data), len(val))  # fmt: skip

    best_mae, best_path = np.inf, run_dir / "best.pth"
    with open(run_dir / "log.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss", "train_mae_bpm", "val_mae_bpm"])
        for epoch in range(1, tcfg.epochs + 1):
            model.net.train()
            data.resample()
            order = np.random.default_rng(epoch).permutation(len(data))
            losses, errors = [], []
            for b in range(0, len(order), tcfg.batch_size):
                xs, ys = zip(*(data[i] for i in order[b : b + tcfg.batch_size]), strict=True)
                x = torch.from_numpy(np.stack(xs)).to(model.device)
                y = torch.from_numpy(np.array(ys)).to(model.device)
                pulse = torch.cumsum(model.forward(x), dim=1)  # network predicts the pulse's change
                loss, hr = spectral_hr_loss(pulse, y, **loss_args)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
                errors += (hr - y).abs().tolist()
            val_mae = _validate(model, val, clip_frames, spec.fs_hz, tcfg.loss.bpm_range)
            writer.writerow([epoch, np.mean(losses), np.mean(errors), val_mae])
            fh.flush()
            log.info("epoch %d: loss %.3f | train MAE %.1f BPM | val MAE %s", epoch, np.mean(losses),
                     np.mean(errors), "n/a" if val_mae is None else f"{val_mae:.1f} BPM")  # fmt: skip
            ckpt = {"model": model.net.state_dict(), "name": tcfg.model, "epoch": epoch, "val_mae": val_mae}
            torch.save(ckpt, run_dir / "last.pth")
            improved = val_mae is not None and val_mae < best_mae
            if improved or not best_path.exists():  # without validation data, keep the first epoch
                best_mae = val_mae if improved else best_mae
                torch.save(ckpt, best_path)
    return best_path


def _validate(model: DeepModel, val: list, clip_frames: int, fs_hz: float, bpm_range) -> float | None:
    model.net.eval()
    errors = []
    for d in val:
        hr = predict_recording_hr(model, d["crops"], d["valid"], clip_frames, fs_hz, bpm_range)
        if hr is not None:
            errors.append(abs(hr - float(d["hr_ref_bpm"])))
    return float(np.mean(errors)) if errors else None


def save_split(split: dict, path: Path) -> None:
    path.write_text(json.dumps(split, indent=1), encoding="utf-8")
