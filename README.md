# FaceVitals

Heart-rate estimation from RGB facial video (rPPG) for the IEEE Signal Processing Cup 2027 (FaceVitals, Round 1).

Status: **M1 (classical end-to-end baseline + evaluation)**. See `docs/STAGES.md` for what each stage does and `docs/DESIGN_NOTES.md` for why.

## Setup
```bash
python3 -m venv .venv            # Python >= 3.10
source .venv/bin/activate
pip install -e ".[dev,mediapipe,eval]"
cp configs/local_paths.example.yaml configs/local_paths.yaml   # fill in; never commit
```

### Models (downloaded, not committed)
```bash
mkdir -p models
# YuNet face detector (MIT), from opencv_zoo
curl -L -o models/face_detection_yunet.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
# MediaPipe Face Landmarker (Apache-2.0)
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

## Run
```bash
# Synthetic clip with a known HR (+ read-back check, exits non-zero if off by > 1 BPM)
python scripts/make_synthetic.py --hr-bpm 72 --out outputs/synth_72.avi

# Full pipeline on a video: HR records to outputs/<name>.jsonl, per-stage dumps
python scripts/run_video.py --input clip.mp4 --debug-dump dumps/clip
# Only timestamps / luminance (M0 mode)
python scripts/run_video.py --input clip.mp4 --capture-only

# Live camera (offline-style processing of the captured frames; webcam demo comes in M2)
python scripts/run_video.py --camera 0 --max-frames 600

# Evaluation reports (paths from configs/local_paths.yaml)
python scripts/evaluate.py --config configs/offline_eval.yaml
```

## Develop
```bash
pytest -q
FACEVITALS_TEST_FACE=/path/to/face.png pytest -q tests/test_pipeline_e2e.py   # real-model test
ruff format . && ruff check .
```

## Layout (M1)
```
facevitals/core/        types (data contracts), registry, config, plugins, log
facevitals/io/          video sources (file, camera, image sequence)
facevitals/quality/     frame quality (luminance)
facevitals/subject/     stage 2: YuNet detector, Kalman/IoU tracker, target lock
facevitals/geometry/    stage 3: MediaPipe landmarks
facevitals/regions/     stage 4: ROI polygons, skin mask, ITA
facevitals/signals/     stages 5-6: buffers, resampling, detrend, band-pass
facevitals/pulse/       stage 7: GREEN/CHROM/POS, SNR, fusion
facevitals/hr/          stage 8: Welch + peak, confidence
facevitals/supervisor/  stage 9: status flags, output sinks
facevitals/runtime/     PipelineCore, OfflineRunner, window analysis
facevitals/eval/        datasets (UBFC, PURE, own), reference, sync, metrics, report
facevitals/debug/       debug dumps, synthetic video generator
scripts/                run_video.py, make_synthetic.py, evaluate.py
configs/                default.yaml, offline_eval.yaml, local_paths.example.yaml
docs/                   STAGES.md, DESIGN_NOTES.md, DATASET_NOTES.md
```
# Pipeline_Face_Vitals
