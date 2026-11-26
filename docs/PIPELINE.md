# The FaceVitals pipeline, step by step

**Goal:** read a face video and say the person's heart rate (HR, in beats per minute).

**The idea (rPPG):** every heartbeat pushes blood into the skin. More blood absorbs a
little more green light, so the skin colour changes very slightly (< 1 %) with each beat.
A camera can see that change. If we measure the skin colour in every frame, we get a
wave that goes up and down with the heartbeat. Counting how fast it repeats = HR.

The hard part: the pulse is tiny, and head movement, lighting changes and camera noise
are 10x bigger. Most of the pipeline is about keeping the pulse and throwing away the rest.

---

## The flow

```
                 VIDEO (frames + real timestamps)
                              |
   1. video.py                |  read frame + its time
                              v
   2. face.py     find the face (YuNet) -> keep the same person (tracker)
                  -> 478 face points (MediaPipe) -> smooth the points over time
                              |
              +---------------+-----------------------------+
              |                                             |
   3. roi.py  cut 5 skin patches                 deep.py  cut a 72x72 face image
              (forehead, 2 cheeks,               (only if a deep model is on)
               2 under-eyes)                                |
              keep only skin pixels                         |
              -> average colour (R,G,B)                     |
              |                                             |
   4. signals.py  store every frame                         |
                  every 1 s take the last 10 s:             |
                  - put on an even 30 Hz time grid          |
                  - remove slow drift (lighting)            |
                  - keep only 0.7-3.5 Hz (42-210 BPM)       |
              |                                             |
   5. pulse.py    colour -> pulse wave                      v
                  (POS, CHROM, GREEN) per patch       EfficientPhys / PhysNet
              |                                       -> pulse wave
              +---------------------+-----------------------+
                                    |
                  score every pulse wave (SNR = how clean)
                  mix the clean ones, ignore the noisy ones
                  spectrum peak of the mix = HR
                                    |
   6. pipeline.py  one result per second:
                   HR + confidence + flag (OK / NO_SIGNAL / TARGET_LOST / MASKED_PARTIAL)
                                    |
              +---------------------+---------------------+
              |                                           |
   run_video.py: print / save                 evaluate.py: compare with the
   HR per second                              device's PR for every video -> report
```

---

## Each part in simple words

### 1. Read the video (`video.py`)
Gives each frame **with its real time**. Phone videos do not have perfectly even frame
spacing, so we never assume "frame 30 = 1 second".

### 2. Find and follow the face (`face.py`)
- **YuNet** finds all faces in the frame (boxes).
- **Tracker** matches boxes between frames, so the same person keeps the same ID. After a
  face is seen for 5 frames we "lock" on it. If it is gone for more than 1 s, we say
  `TARGET_LOST` and **empty all buffers**, so two people's signals are never mixed.
- **MediaPipe** puts 478 points on the locked face (eyes, nose, cheeks, ...).
- **Smoothing (One-Euro filter):** the points shake by a few pixels every frame. That
  makes the skin patches wobble, which changes their colour more than the pulse does.
  We smooth the points over time: strong smoothing when the head is still, light
  smoothing when it moves (so the patches still follow the head).

### 3. Skin patches (`roi.py`)
- Five patches from the face points: **forehead, left cheek, right cheek, under left eye,
  under right eye**.
- Inside each patch, only **skin-coloured pixels** are kept (beard, hair, glasses, mask,
  shiny spots are dropped).
- Output per frame and patch: **average R, G, B**, and how many pixels were used.
- A patch with less than half skin (e.g. covered by a mask) is marked "not usable".
  Cheeks unusable while the forehead works -> flag `MASKED_PARTIAL`.
- Also computes **skin tone (ITA angle)** to check later that we work for all skin tones.

### 4. Clean the colour signals (`signals.py`)
Every second we take the **last 10 seconds** of each patch:
1. **Even time grid:** re-sample to exactly 30 samples per second (needed for spectra).
   If data is missing for more than 0.5 s, that patch is skipped for this window.
2. **Remove slow drift:** divide by the slow trend -> "how many % brighter/darker than
   normal". This removes lighting level and slow changes (camera auto white balance).
3. **Band-pass 0.7-3.5 Hz:** keep only speeds a heart can have (42-210 BPM).

### 5. From colour to pulse, then to HR (`pulse.py`)
- Three classic methods turn R, G, B into one pulse wave:
  - **GREEN**: just the green channel (blood absorbs green most).
  - **CHROM**: colour differences that cancel shine and brightness changes.
  - **POS**: removes anything that changes R, G, B equally (brightness) and keeps the rest.
- Each method runs on each patch, plus one "combined" patch -> about 18 pulse waves.
- **Deep models** (optional) add one more wave each.
- **SNR score** for each wave: how much of its power sits at one clear frequency (and its
  double) compared with everything else. Clean pulse = high SNR.
- **Mix:** waves with SNR above 0 dB are averaged, cleaner ones count more.
  If no wave is clean enough -> `NO_SIGNAL` and **no HR is given** (better nothing than a
  wrong number).
- **HR** = the strongest frequency of the mixed wave x 60.
- **Confidence (0-1)** = how clean the signal is x how many patches helped.

### 6. One result per second (`pipeline.py`)
`{time, HR, confidence, flags, which patches were used}`. The first 10 s give
`NO_SIGNAL` because the window is not full yet.

For a whole video it also gives three single numbers:
- **(a)** median of all per-second HRs,
- **(b)** one HR from the whole video at once,
- **(c)** HR from the last 10 seconds.

---

## Deep models (optional, `deep.py` + `deep_models.py`)
Instead of colour averages, a neural network looks at the **whole face image** and outputs
a pulse wave.
- Input: the face box made 1.5x bigger and square, held still unless the head really moves,
  resized to **72x72 pixels**, RGB, normalised the same way as when the model was trained.
- Models: **EfficientPhys** and **PhysNet**, with pretrained weights from rPPG-Toolbox.
- Their wave goes into the same SNR scoring and mixing as POS/CHROM/GREEN.
- Turn on: `deep: models: [{name: efficientphys, weights: models/deep/UBFC-rPPG_EfficientPhys.pth}]`

## Training a deep model (`train.py`, `scripts/train.py`)
1. Cut 72x72 face images from every video once and save them (`outputs/cache/`).
2. Split **by person** into train / validation / test (nobody appears in two parts).
3. Show the model random 10 s clips. Our label is only the device PR, so the loss says:
   "the strongest frequency of your wave should be at the PR".
4. Keep the epoch with the lowest validation error (`best.pth`).
5. Evaluate with `scripts/evaluate.py` on the test people only.

## Checking accuracy (`dataset.py`, `evaluate.py`, `scripts/evaluate.py`)
- Reads `PatientDetails_Normal.xlsx` (sheet "Normal"), matches each row to its video.
- Runs the pipeline on each video, compares (a), (b), (c) with the device PR.
- Report: average error (MAE), RMSE, correlation, Bland-Altman plot, and the same split by
  skin tone, age, lighting, health condition.
- `--cached` saves each video's patch colours the first time, so later runs with different
  signal settings take seconds instead of minutes.

## Where the settings live
All numbers are in `configs/default.yaml`, each with a comment. To change one, make a small
YAML with only that key and pass `--config my.yaml` (or `--set key=value` for evaluate.py).

## Files
| File | Job |
|---|---|
| `facevitals/video.py` | read frames + times |
| `facevitals/face.py` | find, follow and point-map the face; smooth points |
| `facevitals/roi.py` | skin patches, skin mask, skin tone |
| `facevitals/signals.py` | buffer, even grid, drift removal, band-pass |
| `facevitals/pulse.py` | POS/CHROM/GREEN, SNR, mixing, HR, confidence |
| `facevitals/pipeline.py` | ties everything together, one result per second |
| `facevitals/deep.py`, `deep_models.py` | deep models |
| `facevitals/train.py` | deep model training |
| `facevitals/dataset.py`, `evaluate.py` | our Excel sheet, accuracy report |
| `facevitals/traces.py` | save / replay patch colours (fast re-evaluation) |
| `scripts/run_video.py` | run on one video or the webcam |
| `scripts/evaluate.py` | run on the whole dataset |
| `scripts/train.py` | train a deep model |
