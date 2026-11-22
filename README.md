# FaceVitals

Heart-rate estimation from RGB facial video (rPPG) for the IEEE Signal Processing Cup 2027 (FaceVitals, Round 1).

Status: **M0 (skeleton)**. See `docs/STAGES.md` for what each stage does and `docs/DESIGN_NOTES.md` for why.

## Setup
```bash
python3 -m venv .venv            # Python >= 3.10
source .venv/bin/activate
pip install -e ".[dev]"
cp configs/local_paths.example.yaml configs/local_paths.yaml   # fill in; never commit
```

## Run
```bash
# Synthetic clip with a known HR (+ read-back check, exits non-zero if off by > 1 BPM)
python scripts/make_synthetic.py --hr-bpm 72 --out outputs/synth_72.avi

# Read a video, log real timestamps and luminance, dump per-stage outputs
python scripts/run_video.py --input outputs/synth_72.avi --debug-dump dumps/m0

# Live camera
python scripts/run_video.py --camera 0 --max-frames 300
```

## Develop
```bash
pytest -q
ruff format . && ruff check .
```

## Layout (M0)
```
facevitals/core/        types (data contracts), registry, config, plugins, log
facevitals/io/          video sources (file, camera)
facevitals/quality/     frame quality (luminance)
facevitals/supervisor/  output sinks (JSON lines)
facevitals/debug/       debug dumps, synthetic video generator
scripts/                run_video.py, make_synthetic.py
configs/                default.yaml, local_paths.example.yaml
```
