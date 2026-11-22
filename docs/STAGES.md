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

## Stage 2: Subject manager (M1)

**Purpose.** Find faces, track them with stable IDs, lock on one target, and tell later stages when to reset.

**Code.** `subject/detectors/{base,yunet}.py`, `subject/kalman_box.py`, `subject/tracker.py`, `subject/target_lock.py`, `subject/subject_manager.py`.

**I/O.** `Frame` → `SubjectState(bbox_xyxy, track_id, id_conf, state, events)`.

**Config.** `subject.detector`, `subject.detect_every_n`, `subject.tracker.*`, `subject.lock.*`.

**How to debug.** Log lines `Locked on track N at t=…`, `Target N lost at t=…`, `Buffers reset at t=…`. Good: one lock near the start and no losses on a single-person clip. Frequent lock/loss means the detector misses the face (check `score_thresh`, lighting) or `t_hold_sec` is too short. `dumps/<run>/capture/frames.npz` has a per-frame `locked` array.

## Stage 3: Face geometry (M1)

**Purpose.** 478 landmarks of the target face (raw, no smoothing in pass 1).

**Code.** `geometry/landmarkers/{base,mediapipe_mesh}.py`. **Config.** `geometry.landmarker` (model path, `crop_margin`).

**How to debug.** If ROIs are missing on frames where the target is locked, the landmarker returned None (face too small in the crop, extreme pose). Draw the polygons (see the snippet in `docs/DESIGN_NOTES.md` D1.15; overlay video comes in M2).

## Stage 4: Regions & skin (M1)

**Purpose.** Per ROI: mean RGB of raw skin pixels, skin fraction, valid flag.

**Code.** `regions/roi_definitions.py` (edit ROIs here), `regions/skin.py`, `regions/region_analyzer.py`, `regions/ita.py`.

**I/O.** `Frame` + `FaceGeometry` → `RegionResult(measurements: list[RoiMeasurement], polygons_xy, ita_deg)`.

**Config.** `regions.rois`, `regions.skin_masker`, `regions.min_skin_fraction`, `regions.min_pixels`, `regions.ita_*`.

**How to debug.** `dumps/<run>/pulse/summary.jsonl` → `valid_fraction` per ROI per window. Good: ≈ 1.0 for all ROIs on an unoccluded face. A low cheek fraction with a mask/beard is expected (and sets `MASKED_PARTIAL`). Low everywhere usually means the skin thresholds do not fit the lighting.

## Stage 5: Traces (M1)

**Purpose.** Buffer per-ROI samples with real timestamps; resample each window to a uniform `fs_hz`.

**Code.** `signals/buffers.py`, `signals/resample.py`, `signals/traces.py`.

**Config.** `signals.*` (`fs_hz`, `window_sec`, `hop_sec`, `gap_mark_sec`, `max_gap_sec`, `max_invalid_fraction`).

**How to debug.** `summary.jsonl` → `dropped_rois` gives the reason an ROI was not used in a window (`invalid in 45% of frames`, `gap of 0.80 s`, …). `signals/w*.npz` → `raw__<roi>` (T, 3) RGB and `gaps_mask`.

## Stage 6: Conditioning (M1)

**Purpose.** Relative traces `x / trend − 1`, then band-pass. A list of steps; remove one to ablate it.

**Code.** `signals/detrend.py`, `signals/bandpass.py`, `signals/conditioner.py`. **Config.** `conditioning.steps`.

**How to debug.** `signals/w*.npz` → `cond__<roi>`: should look like a small (≈ 0.1–1 %) oscillation around 0. Large spikes come from motion or exposure jumps (passes 2/3).

## Stage 7: Pulse & fusion (M1)

**Purpose.** GREEN / CHROM / POS per ROI (+ combined ROI), SNR per candidate, SNR-weighted fusion with sign alignment.

**Code.** `pulse/classical/*.py`, `pulse/snr.py`, `pulse/fusion.py`, `runtime/analysis.py`. **Config.** `pulse.*`.

**How to debug.** `summary.jsonl` → `candidates` with `snr_db` and `weight`. Good: several candidates > 0 dB that agree. All ≤ 0 dB → `NO_SIGNAL`. `signals/w*.npz` → `cand__<method>__<roi>`, `fused`, `freqs_hz`, `power`.

## Stage 8: HR (M1)

**Purpose.** Welch spectrum of the fused pulse, parabolic peak → HR; confidence from SNR and number of ROIs.

**Code.** `hr/spectrum.py`, `hr/estimator.py`, `hr/confidence.py`. **Config.** `hr.*`.

**How to debug.** Plot `power` vs `freqs_hz * 60` from a window dump: one clear peak = good; several similar peaks = ambiguous (low confidence expected).

## Stage 9: Output (M1)

**Purpose.** `OutputRecord` per hop with HR, confidence, flags (`OK`, `NO_SIGNAL`, `TARGET_LOST`, `MASKED_PARTIAL`) and contributing ROIs, written as JSON lines.

**Code.** `supervisor/status.py`, `supervisor/output.py`, `runtime/core.py`, `runtime/offline.py`.

**How to debug.** `outputs/<name>.jsonl`. Every hop has a record; `hr: null` always comes with `NO_SIGNAL` or `TARGET_LOST`.

## Evaluation (M1)

**Code.** `eval/datasets/{base,ubfc,pure,own}.py`, `eval/reference.py`, `eval/sync.py`, `eval/metrics.py`, `eval/bland_altman.py`, `eval/subgroups.py`, `eval/runner.py`, `eval/report.py`; `scripts/evaluate.py`; `configs/offline_eval.yaml`.

**Run.** `python scripts/evaluate.py --config configs/offline_eval.yaml [--datasets own_clinical] [--limit 5]` → `outputs/eval/<date>_<config hash>/index.md`.

**How to debug.** Each dataset folder has `status.csv` (ok / missing_video / failed + reason), `per_window.csv` or `per_recording.csv`, and `report.md`. Waveform mode: `status.csv` also has `sync_offset_sec` and `sync_corr` per recording (good: |offset| well under 1 s and corr > 0.3).
