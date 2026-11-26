# Notes: why things are the way they are

## Design decisions

1. **Raw pixels only for the signal.** The pulse is a < 1 % colour change. Brightening or denoising the frame (gamma, CLAHE) is non-linear and destroys it. Enhancement may later be used only on a *copy* for the face detector.
2. **Real timestamps.** Phone videos have a variable frame rate (one test video steps 35.0/36.7 ms), so we never use `index / fps`. `signals.resample` puts samples on a uniform 30 Hz grid. Gaps over 0.5 s make that region unusable for the window instead of being invented.
3. **Buffers are cleared when the target face is acquired or lost**, so the signals of two different people are never mixed.
4. **Ratio detrending** `x / trend − 1` (trend by smoothness priors, cutoff 0.3 Hz). This removes brightness and slow drift and is the normalisation CHROM/POS expect, so the pulse methods take these relative traces. The cutoff is given in Hz; λ = 1 / (2 − 2 cos(2π f_c / f_s)).
5. **Fusion.** Every method × region (+ a pixel-weighted "combined" region) is a candidate. Weight ∝ max(SNR − 0 dB, 0), signs aligned to the best candidate. If nothing is above 0 dB → `NO_SIGNAL`, no number.
6. **Confidence** = sigmoid((SNR − 3 dB) / 2 dB) × min(1, regions / 3).
7. **Three per-video estimates** for the clinical data (one device PR value per video): (a) median of 10 s windows, (b) one estimate over the whole video, (c) last 10 s. We choose the primary one after seeing results.
8. **Skin tone (ITA)** is computed per subject from well-lit recordings (`lighting` bright/unspecified) and copied to all their recordings, because ITA from a dim video is wrong. Groups I–VI use the standard thresholds 55/41/28/10/−30°.
9. **Within tolerance** = max(5 BPM, 10 %), the usual summary of ANSI/AAMI EC13. Check the exact wording before quoting it.
10. **Tracker without Kalman** (simplification): faces are matched by box overlap every frame. Add a Kalman filter when we test crossing faces (competition condition 3).

11. **Deep models in PyTorch (rPPG-Toolbox)**, not open-rppg's JAX/Keras: one framework for both inference and training, and the toolbox's pretrained `.pth` weights load unchanged into `deep_models.py`. Preprocessing copies the toolbox's: face box ×1.5, 72×72 `INTER_AREA`, RGB, Standardized (EfficientPhys) or DiffNormalized (PhysNet). Outputs are pulse derivatives, so they are integrated with `cumsum`. Licence: Responsible AI License v1.1 (kept in `models/deep/`); PhysNet is research-only.
12. **Training loss without waveforms.** Our labels are one PR per video. The loss is the cross-entropy between the clip's normalised power spectrum (40–180 BPM, 1 BPM bins) and a Gaussian (σ 3 BPM) at the PR. This assumes a roughly constant HR within a recording.

## Open tuning items (need labelled data, do not tune by eye)

- On real videos many windows give SNR < 0 dB → `NO_SIGNAL`. Causes seen: camera white-balance drift (up to 8 %) and brightness jumps (3–4 %), both 10× the pulse. Our POS gave the same per-window HR as rPPG-Toolbox's POS on the same data in most windows. Candidates to tune with `scripts/evaluate.py`: `pulse.snr_delta_hz` (0.1 Hz is narrow for 8 s Welch segments, whose peak is ±0.25 Hz wide), `pulse.snr_floor_db`, `signals.trend_cutoff_hz`.

## Clinical dataset (`PatientDetails_Normal.xlsx`)

- Sheet **Normal**: 194 recordings, 103 subjects (`S_N<k>` prefix). IDs include lighting variants `Dim_/Med_/Bright_Task1..3`, which give **real** low-light data.
- Skin tone labels present: fair 57, medium fair 72, dark 65 (no "medium dark"). Age 5–77, 23 recordings 60+.
- 4 recordings are flagged by the health keywords (palpitations, heart problem, cardiac, DCM). The list is in `configs/eval.yaml`.

**Issues to fix in the workbook**
1. **Sheet "Copy of Normal" is NOT masked**: patient names and Google Drive links. Delete it before sharing the file.
2. Sheet "Abnormal": all 101 IDs are `S_AB1_Resting`, the gender column has no header, temperature is `TEM(F)`, and there is a summary table in the extra columns. Not used until fixed.
3. S_N60 and S_N61 have different skin-tone labels on different recordings.
4. Reference device for PR: unknown.
