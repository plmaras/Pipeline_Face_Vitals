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
