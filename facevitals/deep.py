"""Deep rPPG models: face crops -> pulse signal. Used by the pipeline and by training.

    model = DeepModel("efficientphys", "models/deep/UBFC-rPPG_EfficientPhys.pth")
    pulse = model.predict(clip)        # clip: (T, 72, 72, 3) uint8 RGB face crops at 30 fps

How a model sees the face (matches how rPPG-Toolbox trained the pretrained weights):
    1. Face box from our detector, enlarged 1.5x around its centre (forehead, chin and a
       bit of background), made square, kept still unless the face moves > 2 % (jitter of
       the crop would look like a colour change).
    2. Resized to 72 x 72 with INTER_AREA, RGB, no skin mask.
    3. Normalised over the clip: EfficientPhys -> z-score ("Standardized");
       PhysNet -> frame differences / sums, scaled ("DiffNormalized").
    4. Run in chunks of the model's training length (180 / 128 frames); overlapping
       chunks are averaged. The output is the pulse's frame-to-frame change, so we
       integrate it (cumsum) to get the pulse.

The pulse then joins POS/CHROM/GREEN as one more candidate in pulse.estimate_hr.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from facevitals.face import Box


@dataclass(frozen=True)
class ModelSpec:
    chunk_frames: int  # frames per forward pass (the length the model was trained on)
    input_type: str  # "standardized" or "diffnormalized"
    crop_size: int = 72
    fs_hz: float = 30.0  # frame rate the model expects
    licence: str = ""


MODEL_SPECS = {
    "efficientphys": ModelSpec(180, "standardized", licence="rPPG-Toolbox RAIL v1.1"),
    "physnet": ModelSpec(128, "diffnormalized", licence="rPPG-Toolbox RAIL v1.1; research only"),
}


# ---------------------------------------------------------------- face crop
def square_box(box: Box, scale: float) -> Box:
    """Square box around the face centre, side = scale x the longer face side."""
    x0, y0, x1, y1 = box
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, scale * max(x1 - x0, y1 - y0) / 2
    return (cx - half, cy - half, cx + half, cy + half)


class FaceCropper:
    """Crops the (enlarged, stabilised) face box and resizes it to the model size."""

    def __init__(self, scale: float = 1.5, move_tolerance: float = 0.02, size: int = 72):
        self.scale, self.tol, self.size = scale, move_tolerance, size
        self.box: Box | None = None

    def reset(self) -> None:
        self.box = None

    def crop(self, image_bgr: np.ndarray, face_box: Box) -> np.ndarray:
        new = square_box(face_box, self.scale)
        if self.box is None or self._moved(new):
            self.box = new
        h, w = image_bgr.shape[:2]
        x0, y0, x1, y1 = self.box
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
        crop = cv2.resize(image_bgr[y0:y1, x0:x1], (self.size, self.size), interpolation=cv2.INTER_AREA)
        return crop[..., ::-1].copy()  # RGB, like the training data

    def _moved(self, new: Box) -> bool:
        side = self.box[2] - self.box[0]
        return max(abs(a - b) for a, b in zip(new, self.box, strict=True)) > self.tol * side


def frames_on_grid(
    t_sec: np.ndarray, frames: np.ndarray, grid: np.ndarray, max_gap_sec: float
) -> tuple[np.ndarray | None, str]:
    """Pick, for each time on the uniform grid, the nearest frame (crops cannot be
    interpolated meaningfully). None if frames do not cover the grid or a gap is too long."""
    if len(t_sec) < 2 or grid[0] < t_sec[0] - 0.1 or grid[-1] > t_sec[-1] + 0.1:
        return None, "face crops do not cover the window"
    if np.diff(t_sec[(t_sec >= grid[0] - max_gap_sec) & (t_sec <= grid[-1])]).max(initial=0) > max_gap_sec:
        return None, "gap in face crops"
    idx = np.clip(np.searchsorted(t_sec, grid), 1, len(t_sec) - 1)
    idx -= (grid - t_sec[idx - 1]) < (t_sec[idx] - grid)  # nearer of the two neighbours
    return frames[idx], ""


# ---------------------------------------------------------------- preprocessing
def preprocess(clip: np.ndarray, input_type: str) -> np.ndarray:
    """(T, H, W, 3) uint8 RGB -> (T, 3, H, W) float32, normalised as in rPPG-Toolbox."""
    x = clip.astype(np.float32)
    if input_type == "standardized":
        x = (x - x.mean()) / (x.std() + 1e-7)
    elif input_type == "diffnormalized":
        d = (x[1:] - x[:-1]) / (x[1:] + x[:-1] + 1e-7)  # relative change between frames
        d = d / (d.std() + 1e-7)
        x = np.concatenate([d, np.zeros_like(d[:1])])
    else:
        raise ValueError(f"unknown input_type {input_type}")
    return np.nan_to_num(x).transpose(0, 3, 1, 2).copy()


def chunk_starts(n_frames: int, chunk: int) -> list[int]:
    """Start indices of chunks covering n_frames; the last chunk is aligned to the end."""
    if n_frames <= chunk:
        return [0]
    starts = list(range(0, n_frames - chunk + 1, chunk))
    return starts if starts[-1] + chunk == n_frames else [*starts, n_frames - chunk]


# ---------------------------------------------------------------- model wrapper
def pick_device(name: str = "auto"):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # if torch.backends.mps.is_available():
    #     return torch.device("mps")
    return torch.device("cpu")


class DeepModel:
    def __init__(self, name: str, weights: str | Path | None = None, device: str = "auto"):
        import torch

        from facevitals import deep_models

        if name not in MODEL_SPECS:
            raise ValueError(f"Unknown deep model '{name}'. Available: {sorted(MODEL_SPECS)}")
        self.name, self.spec = name, MODEL_SPECS[name]
        self.device = pick_device(device)
        if name == "efficientphys":
            self.net = deep_models.EfficientPhys(frame_depth=10, img_size=self.spec.crop_size)
        else:
            self.net = deep_models.PhysNet(frames=self.spec.chunk_frames)
        if weights is not None:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            state = state.get("model", state)  # our training checkpoints wrap the weights
            self.net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        self.net.to(self.device).eval()

    def forward(self, x):
        """Differentiable core (also used in training).
        x: torch (B, T, 3, H, W) preprocessed -> (B, T) per-frame output (pulse derivative).
        Chunks of chunk_frames are run separately; overlaps are averaged."""
        import torch

        b, t = x.shape[:2]
        out = torch.zeros(b, t, device=x.device)
        count = torch.zeros(t, device=x.device)
        for s in chunk_starts(t, self.spec.chunk_frames):
            seg = x[:, s : s + self.spec.chunk_frames]
            out[:, s : s + seg.shape[1]] += self._run_chunk(seg)
            count[s : s + seg.shape[1]] += 1
        return out / count

    def _run_chunk(self, seg):
        import torch

        if self.name == "physnet":
            return self.net(seg.permute(0, 2, 1, 3, 4))  # (B, 3, T, H, W) -> (B, T)
        # EfficientPhys: one clip at a time (it differences consecutive frames), the extra
        # last frame keeps the output length = T, and T must be a multiple of 10 (TSM).
        outs = []
        for clip in seg:
            n = clip.shape[0] // 10 * 10
            frames = torch.cat([clip[:n], clip[n - 1 : n]])
            y = self.net(frames)[:, 0]
            outs.append(torch.cat([y, y[-1:].expand(clip.shape[0] - n)]))
        return torch.stack(outs)

    def predict(self, clip: np.ndarray) -> np.ndarray:
        """(T, H, W, 3) uint8 RGB crops at spec.fs_hz -> (T,) pulse."""
        import torch

        x = torch.from_numpy(preprocess(clip, self.spec.input_type))[None].to(self.device)
        with torch.no_grad():
            diff = self.forward(x)[0].float().cpu().numpy()
        return np.cumsum(diff)  # the networks predict the pulse's change per frame
