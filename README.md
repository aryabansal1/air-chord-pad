# Air Chord Pad

CIS 5810 final project. A webcam instrument for people who sing but don't play: hold up 0–5 fingers
and the app plays (or sings) that chord.

| fingers | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| chord | silence | C | Dm | F | G | Am |

Pipeline: `webcam (OpenCV) -> MediaPipe HandLandmarker (21 landmarks) -> MLP classifier -> majority-vote smoothing -> audio engine`.

Audio modes (switch live with keys `1`/`2`/`3`):

1. **synth** – sawtooth chord pad only.
2. **mix** – your mic plus the chord pad underneath (the baseline).
3. **vocoder** – 16-band channel vocoder: your voice's loudness in each band shapes the chord, so the chord "sings" your words.

## Setup (macOS)

```bash
git clone https://github.com/aryabansal1/air-chord-pad && cd air-chord-pad
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # offline checks, no camera needed
```

The MediaPipe hand model downloads itself to `models/hand_landmarker.task` on first run.
macOS asks for **Camera** and **Microphone** access for your terminal app the first time; allow both
(System Settings → Privacy & Security). **Use headphones** in mix/vocoder mode or the speakers feed back
into the mic.

## Run

```bash
python -m airchord.app                   # vocoder mode, MLP classifier, smoothing on
python -m airchord.app --mode mix        # baseline
python -m airchord.app --classifier rule # midterm finger-count rule
python -m sounddevice                    # list audio devices; pass --input-device/--output-device
```

Keys: `1` synth, `2` mix, `3` vocoder, `c` MLP/rule, `s` smoothing on/off, `r` start/stop recording,
`q` quit. Recordings (video + audio merged with ffmpeg if it is installed) and a per-frame timing log go
to `recordings/`.

## Reproduce the results

```bash
# HaGRIDv2 landmarks (runs MediaPipe on the 512px mirror; a few GB download)
python scripts/build_hagrid_landmarks.py --split train --shards-per-gesture 6
python scripts/build_hagrid_landmarks.py --split test  --shards-per-gesture 2
python scripts/train_classifier.py                  # -> models/chord_mlp.npz, results/hagrid_eval.json
python scripts/eval_photos.py path/to/air_chord_pad_photos   # midterm photo set, folders 0..5
python scripts/eval_smoothing.py                    # flicker vs delay of the smoother
python scripts/eval_smoothing.py --log recordings/frames.csv # same, on a real session
python scripts/bench_latency.py path/to/photos --live        # latency table (--live opens audio device)
python scripts/render_demo_audio.py voice.wav       # render all three modes offline
```

HaGRID gestures used: fist → 0, one → 1, peace / two_up → 2, three / three2 / three3 → 3, four → 4,
palm / stop → 5. HaGRID's train/test split has different people, so the test score is for new users.

## Layout

- `airchord/landmarks.py` – features (normalized landmarks, bend angles, fingertip distances) and the midterm rules
- `airchord/classifier.py` – MLP inference in plain NumPy (weights in `models/chord_mlp.npz`)
- `airchord/smoothing.py` – majority-vote smoother with no-hand timeout
- `airchord/audio.py` – synth, mix, vocoder, `sounddevice` stream
- `airchord/app.py` – live app
- `scripts/` – dataset build, training, evaluation, latency benchmark
