# FaceVitals

Heart rate from a face video (remote photoplethysmography, rPPG) for the IEEE Signal Processing Cup 2027 (FaceVitals, Round 1).

## How it works

```
video frame ──► face.py      find the target face (YuNet), keep it across frames, 478 landmarks (MediaPipe)
            ──► roi.py       5 skin regions (forehead, cheeks, under-eyes): mean colour of skin pixels
            ──► signals.py   store per frame; every second take the last 10 s, resample, detrend, band-pass
            ──► pulse.py     POS / CHROM / GREEN per region, score by SNR, combine, spectrum peak = HR
            ──► pipeline.py  one record per second: HR, confidence, flags
```

Flags: `OK`, `NO_SIGNAL` (no trustworthy pulse, or the first 10 s), `TARGET_LOST` (no face), `MASKED_PARTIAL` (cheeks covered, HR from forehead/under-eyes). HR is empty unless we trust it.

| File | What it does |
|---|---|
| `facevitals/config.py` | loads `configs/default.yaml` (all settings, with comments) + your overrides |
| `facevitals/video.py` | reads frames with their real timestamps |
| `facevitals/face.py` | detector, tracker/target lock, landmarks |
| `facevitals/roi.py` | ROI polygons, skin mask, skin tone (ITA) |
| `facevitals/signals.py` | buffer, resampling, detrending, band-pass |
| `facevitals/pulse.py` | GREEN/CHROM/POS, SNR, fusion, HR, confidence |
| `facevitals/pipeline.py` | ties it together; `process_video()` for a whole file |
| `facevitals/dataset.py` | reads our clinical Excel sheet and finds the videos |
| `facevitals/evaluate.py` | MAE/RMSE/r/Bland-Altman, subgroup tables, report |
| `facevitals/synthetic.py` | test video with a known heart rate |
| `facevitals/deep.py` | deep models: face crop → preprocessing → network → pulse (joins the fusion as one more candidate) |
| `facevitals/deep_models.py` | EfficientPhys and PhysNet networks (PyTorch, from rPPG-Toolbox) |
| `facevitals/train.py` | fine-tuning on our videos: face-crop cache, subject split, spectral PR loss, training loop |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,deep]"      # leave out 'deep' if you only use POS/CHROM/GREEN

mkdir -p models   # model files (not in git)
curl -L -o models/face_detection_yunet.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

cp configs/local_paths.example.yaml configs/local_paths.yaml   # then edit the two paths

# pretrained deep-model weights (from rPPG-Toolbox's final_model_release/), plus its licence
mkdir -p models/deep
cp ../rppg/rPPG-Toolbox/final_model_release/{UBFC-rPPG,PURE}_EfficientPhys.pth models/deep/
cp ../rppg/rPPG-Toolbox/final_model_release/{UBFC-rPPG,PURE}_PhysNet_DiffNormalized.pth models/deep/
cp ../rppg/rPPG-Toolbox/LICENSE models/deep/rPPG-Toolbox_LICENSE
```

## Use

```bash
# one video: prints HR per second + the per-video estimates
python scripts/run_video.py --input Test-Videos/S_N1_Resting.mov
python scripts/run_video.py --input Test-Videos/S_N1_Resting.mov --debug   # + per-window details

# live camera for 30 s
python scripts/run_video.py --camera 0 --seconds 30

# the whole clinical dataset -> outputs/eval/<date>_<settings>/report.md
python scripts/evaluate.py            # or --limit 3 for a quick check

# tests (the real-model test needs a face photo; never commit it)
pytest -q
FACEVITALS_TEST_FACE=/path/to/face.png pytest -q
```

## Deep models

Turn one on with a small YAML (e.g. `deep.yaml`) and `--config deep.yaml`:
```yaml
deep:
  models: [{name: efficientphys, weights: models/deep/UBFC-rPPG_EfficientPhys.pth}]
pulse:
  methods: []          # deep model only; keep [pos, chrom, green] to combine both
```
Its pulse becomes one more candidate (`roi: face`) in the SNR-weighted fusion. Models: `efficientphys` (2D CNN, 180-frame chunks) and `physnet` (3D CNN, 128-frame chunks), both on 72×72 face crops. To add another rPPG-Toolbox model, copy its class into `deep_models.py` and add one line to `MODEL_SPECS` in `deep.py`.

**Pretrained weights on our test videos:** on S_N3 (device PR 74), PhysNet-PURE gave 74 BPM over the whole video, but single 10 s windows jumped around (SNR < 0 dB). The models were trained on young lab subjects, so they need fine-tuning on our data.

## Training (fine-tuning on our videos)

```bash
python scripts/train.py                      # settings in configs/train.yaml
python scripts/train.py --limit 5 --epochs 1 # quick check that everything runs
```
1. Face crops are extracted once per video into `outputs/cache/` (about 30 s per video).
2. Subjects are split into train / val / test, so **no person is in two parts**. The split is saved to `split.json`. Reuse it (`split.file` in `configs/train.yaml`) to compare models fairly.
3. Training uses random 10 s clips with the device PR as the label. The loss turns the predicted pulse into a 40–180 BPM spectrum and pushes its peak to the PR (we have no pulse waveforms, only one PR per video).
4. After each epoch the validation MAE is logged to `log.csv`, and the best epoch is saved as `best.pth`.

Then evaluate **only on the test subjects**, using the command `train.py` prints:
```bash
python scripts/evaluate.py --split outputs/train/<run>/split.json --subset test \
  --set deep.models='[{name: efficientphys, weights: outputs/train/<run>/best.pth}]'
```
Use a machine with an NVIDIA GPU for real training (`device: auto` picks CUDA). On a laptop CPU, a step of 4 × 10 s clips is very slow, and Apple's `mps` backend is untested here.

To change a setting, make a small YAML with only that key, e.g. `my.yaml`:
```yaml
pulse:
  methods: [pos]
```
and pass `--config my.yaml`. For evaluation, put it under `pipeline_overrides` in `configs/eval.yaml`.

## When an HR looks wrong

Run with `--debug` and open `outputs/<name>.windows.jsonl`. Per second it lists:
- `dropped_rois`: regions not used and why (occluded, gap in face tracking);
- `candidates`: every method × region with its `snr_db` and fusion `weight`. Good windows have several candidates above 0 dB that agree; if all are below 0 dB the output is `NO_SIGNAL`.

If the face is lost often (`TARGET_LOST`), check lighting and `detector.score_thresh`.

## Privacy

Never commit videos, face images, the Excel sheet or `configs/local_paths.yaml` (all are in `.gitignore`). Reports use recording IDs (`S_N1_Resting`) only. See `docs/NOTES.md` for dataset issues, including an unmasked sheet in the workbook.

## Planned improvements (not built yet)

Kalman tracker for crossing faces, illumination/motion removal (NLMS), camera exposure lock, HR smoothing over time, more deep models (FacePhys from open-rppg, PhysFormer) and ONNX export for the Pi, degraded-video tools, webcam overlay, Raspberry Pi tuning. The earlier, larger version of the code is in git history (commit `e3424df`).
