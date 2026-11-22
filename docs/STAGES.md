# Stages

One section per stage: purpose, inputs/outputs, config keys, how to debug. Filled in as milestones land.

## Stage 1: Capture & frame quality (M0)

**Purpose.** Deliver raw frames with their **real** timestamps, plus a per-frame quality record.

**Code.** `facevitals/io/sources.py` (`VideoFileSource`, `CameraSource`), `facevitals/quality/frame_quality.py`.

**I/O.** Source → `Frame(image_bgr (H,W,3) uint8 BGR, t_sec, index)` → `FrameQuality(luminance, noise=None, blur=None, blockiness=None)`.

**Config keys.** `capture.camera_index`, `capture.camera_width`, `capture.camera_height`, `capture.camera_fps`, `capture.gap_warn_periods`.

**How to debug.**
```bash
python scripts/run_video.py --input clip.mp4 --log-every 1 --debug-dump dumps/x
```
- Look at the final `Summary:` line. For a constant-frame-rate file, `dt_ms_min == dt_ms_max ≈ 1000/fps` and `dt_ms_std ≈ 0`. For phone videos, expect a small spread (e.g. 35–36.7 ms). A large `dt_ms_max` means dropped frames or a gap in the recording.
- `Finished ...: N gaps, M repaired timestamps`. M > 0 means the container gave unusable timestamps; check the warning.
- `dumps/x/capture/frames.npz` holds `t_sec` and `luminance` per frame. Plot luminance over time: sudden steps mean auto-exposure changes (bad for rPPG; pass 2 locks exposure).

## Stages 2–9
Added in M1–M3.
