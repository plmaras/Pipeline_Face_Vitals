# Design notes

Every non-obvious decision: **what**, **why**, **alternatives considered**. Newest milestone last.

## M0: Skeleton

### D0.1 Config: plain dataclasses + small strict loader (not pydantic)
- **What:** `facevitals/core/config.py` defines one frozen dataclass per config section. A ~60-line loader converts YAML into them and raises `ConfigError` with the full key path on unknown keys or wrong types.
- **Why:** one less dependency, and students can read the whole loader. Strictness matters: a typo like `hr_bmp` must be an error, not a silent fallback to the default.
- **Source of truth:** the dataclass defaults. `configs/default.yaml` mirrors them with comments; `tests/test_config.py::test_default_yaml_matches_dataclass_defaults` keeps them in sync.
- **Alternative:** pydantic v2 (better error messages, more features, extra dependency, more magic).

### D0.2 Container timestamps via OpenCV `CAP_PROP_POS_MSEC`
- **What:** `VideoFileSource` reads `CAP_PROP_POS_MSEC` right after `read()`. That is the PTS of the frame just decoded.
- **Verified:** CFR AVI/MP4 written by OpenCV (0, 33.3, 66.7 ms, ...) and a phone `.mov` (VFR: 35.0 / 36.7 ms steps, nominal 28.3 fps). The VFR case is why we never use `index / fps`.
- **Fallback:** if a backend reports a non-increasing timestamp, use previous + nominal period, log a warning once, and count the cases (`n_fixed_timestamps`).
- **Alternative:** PyAV (exact PTS for every container, extra dependency). Revisit if we meet a container where OpenCV timestamps are wrong.

### D0.3 Camera timestamps: `time.monotonic()` after `grab()`
- `grab()` returns when the frame has been captured. `retrieve()` (decode) can take milliseconds, so we read the clock between the two. `monotonic` is immune to wall-clock changes. Driver-side hardware timestamps are not exposed portably by OpenCV.

### D0.4 Luminance = Rec. 601 luma mean, 8-bit units
- This is a pixel statistic, **not lux**. It depends on exposure and gain. Lux comes only from a lux meter (or dataset metadata).

### D0.5 Synthetic generator: skin patch, multiplicative pulse, PBV weights
- **Model:** `skin_c(t) = skin_c * (1 + A * w_c * p(t))`, with `w` ≈ the blood-volume-pulse signature (0.33, 0.77, 0.53) (de Haan & van Leest 2014), normalised so green gets exactly `A`. The modulation is multiplicative because the pulse changes the *fraction* of reflected light, so low light reduces the absolute pulse amplitude as it does in reality.
- **Default noise 2.0** (8-bit units) also dithers the uint8 quantisation: a 0.5 % pulse on a value of 140 is < 1 grey level.
- **Files are lossless FFV1** in `.avi`, so the only compression is the explicit, configurable JPEG step.
- **Drops and jitter:** a written file is constant-frame-rate, so true timestamps go into the `.gt.npz` sidecar. The in-memory `SyntheticVideoSource` yields the true timestamps directly.
- **Face-image mode deferred to M1:** M0 has no detector or landmarker to exercise.
- **Alternative:** a full face renderer (overkill for unit tests).

### D0.6 `OutputRecord` validates hard rule 4 at construction
- An empty `flags` tuple, a confidence outside [0, 1], or `OK` without an HR raises immediately. An invalid record cannot exist, so no stage can emit one.

### D0.7 Environment
- Project-local `.venv` (Python 3.12 from Anaconda) with `pip install -e ".[dev]"`. Heavy optional dependencies (mediapipe, torch, jax, onnxruntime) will be extras added by the milestone that needs them, imported lazily inside their plug-ins.

### D0.8 Section 3 vs CORE table: ROI set
- Section 3 lists forehead, cheeks, nose, chin. The CORE table (pass 1) lists forehead, left/right cheek, left/right periocular. **We follow the CORE table.** Nose and chin can be added later in `roi_definitions.py`.

### D0.9 Dataset in the workspace
- `../Dataset_rPPG-10` is *not* the clinical dataset of Section 6.2. Per the team, it is ignored.

## M1: Classical end-to-end baseline + evaluation

### D1.1 Landmarks: MediaPipe Face Landmarker (Tasks API), IMAGE mode, target crop only
- MediaPipe 1.x no longer ships the legacy `mp.solutions.face_mesh`; the Tasks API needs `models/face_landmarker.task` (Apache-2.0, downloaded, not committed).
- IMAGE mode on the target crop (box + 25 % margin): each call is independent → deterministic offline runs, bystanders never get landmarks, cost independent of frame size. VIDEO mode would add internal tracking we cannot control.
- **New dependency:** `mediapipe` (extra `[mediapipe]`, imported lazily). Lighter alternatives: OpenCV LBF facemark (68 points, needs opencv-contrib, coarser forehead coverage) or dlib (68 points, no forehead points).

### D1.2 Detector + tracker
- YuNet (OpenCV `FaceDetectorYN`, MIT, ~230 kB). Images with a long side > 640 px are downscaled for detection only (boxes scaled back). Detection runs every frame by default (`detect_every_n: 1`), and always when no target is locked or the target was unmatched.
- SORT-style tracker: Kalman box `[cx, cy, s, r, vcx, vcy, vs]`, cost `1 - IoU` (single function `association_cost`, extension point for re-ID terms), Hungarian assignment (`scipy.optimize.linear_sum_assignment`). Frames where the detector did not run are not counted as misses.

### D1.3 Lock states (pass 1) and buffer resets
- `SEARCHING → LOCKED` after `stable_frames` matched frames, choosing max `sqrt(area_fraction) − center_weight · distance_from_centre`. `LOCKED → LOST` when unmatched for more than `t_hold_sec`. `LOST → LOCKED` on the next stable face.
- **Every (re)acquisition and every loss emits `BUFFER_RESET`**; the core clears the trace buffer and the HR estimator immediately (hard rule 3).
- Output flag: `TARGET_LOST` whenever no target is locked (both SEARCHING and LOST).

### D1.4 Conditioning produces relative traces; extractors consume them
- `ratio_detrend`: `r = x / trend − 1` per channel (trend by smoothness priors). This is the AC/DC normalisation that CHROM and POS need, done once in stage 6; then `bandpass`.
- **Consequence:** classical extractors take *relative, zero-mean* traces. For POS this is exactly equivalent to the paper's `C / mean(C)` because the projection rows are orthogonal to `[1, 1, 1]`. CHROM is applied to the whole window (paper: 1.6 s overlap-add); POS keeps the 1.6 s overlap-add.
- **Why not detrend-then-POS on raw traces:** subtracting a trend destroys the DC level that POS/CHROM normalise by.
- Each candidate pulse is band-passed again (POS overlap-add and CHROM mixing leak out-of-band energy).

### D1.5 Smoothness-priors cutoff in Hz
- High-pass −3 dB cutoff of `x − trend` is at `λ = 1 / (2 − 2 cos(2π f_c / f_s))` (derived from the filter's frequency response). The config takes `trend_cutoff_hz` (default 0.3 Hz), so it does not change meaning when `fs_hz` changes. Unit-tested.

### D1.6 Candidates and fusion
- Candidates = every classical method × every usable ROI, plus a pixel-weighted **combined** ROI (more pixels → less camera noise). Weight `∝ max(SNR − floor, 0)`, floor 0 dB as designed; sign-aligned to the highest-weight candidate. All weights 0 → `NO_SIGNAL`.
- **Open tuning item (needs labelled data):** with Welch 8 s Hann segments the main lobe is ±0.25 Hz, so `snr_delta_hz = 0.1` captures only part of the peak power and SNRs come out low. On two unlabelled real clips most windows were < 0 dB → `NO_SIGNAL`. Our POS agrees with rPPG-Toolbox's POS on the same traces in most windows, and the toolbox's estimate also jumps between windows, so this is the data (auto white balance drift up to 8 %, motion steps 3–4 %), not a bug. Tune `snr_delta_hz`, `snr_floor_db` and `trend_cutoff_hz` on UBFC/PURE/own data with the eval harness, not by eye.

### D1.7 Confidence (pass 1)
`conf = sigmoid((SNR_fused − 3 dB) / 2 dB) · min(1, n_valid_rois / 3)`. Parameters in `hr:` config. Pass 2 adds branch agreement and Kalman variance.

### D1.8 Output cadence
A record every `hop_sec`, from the first frame: `TARGET_LOST` (no target), `NO_SIGNAL` (warm-up < `window_sec`, or no usable signal), else HR + confidence + flags. Missed hops after a long frame gap are skipped, not emitted in a burst.

### D1.9 Per-recording estimates (scalar mode)
(a) median of window HRs; (b) stages 6–8 on all samples since the last buffer reset (one Welch estimate); (c) the window ending at the last frame. If the whole-clip fusion has no candidate above the SNR floor, (b) is `None` and counts against **coverage**, never replaced by a guess.

### D1.10 ITA
Per frame (every 10th, well-lit frames only) from the skin pixels of all valid ROIs, median L* and b*. Per recording: median. For strata, **subject-level** ITA = median over the subject's well-lit recordings (`lighting` ∈ {bright, unspecified}), carried to all of the subject's recordings (Section 6.4 ITA caveat). Strata thresholds in config. Note: `unspecified` lighting (Resting/Walking recordings) is assumed well lit; verify with the team.

### D1.11 Reference HR and sync (waveform mode)
- Beats detected once per recording (PPG band-pass 0.7–3.5 Hz; ECG 5–30 Hz, |x|). Window reference HR = 60 / mean(IBI) of beats inside the same window; < 3 beats → no reference.
- One offset per recording: Hann overlap-add of window pulses, cross-correlation with the band-passed PPG within ±2 s, max |r|. Convention: video window [a, b] ↔ reference [a + offset, b + offset]. ECG: offset 0 (logged); ECG sync method is a pass-2 item.

### D1.12 Clinical tolerance
`within_tol_pct` uses max(5 BPM, 10 %) from config, the common summary of ANSI/AAMI EC13. **Team to verify the exact wording.**

### D1.13 Own clinical dataset loader
See `docs/DATASET_NOTES.md`. Only the configured sheet is read; `NAME` and `Video Link` are dropped on load; subject ID from the recording ID (`^(S_N\d+)_`); lighting from the ID; video files matched by name `<ID>.<ext>` anywhere under `videos_dir`.

### D1.14 Evaluation dependencies (extra `[eval]`)
`pandas` + `openpyxl` (Excel; lighter alternative: openpyxl alone, more code for grouping), `matplotlib` (Bland–Altman and ITA plots; required by the spec, no lighter equivalent). Core pipeline does not import them.

### D1.15 ROI polygons
Defined in `regions/roi_definitions.py` with MediaPipe indices; names use the **subject's** left/right. Periocular strips are bounded by MediaPipe's `EyeLower2` and `EyeLower3` contours, so the eye and lashes are excluded. Visually checked on two real faces (different skin tones, one with glasses).
