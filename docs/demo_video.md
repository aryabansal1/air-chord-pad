# Demo video: recording checklist (macOS)

Target length: about 90 seconds, so it fits inside the 6-minute first-round slot with time for Q&A.

## Before recording

1. Plug in **wired headphones** (Bluetooth adds about 150–250 ms of delay and the vocoder will feel late).
2. `source .venv/bin/activate && python -m airchord.app` once, and allow Camera + Microphone for the terminal.
3. Light from the front, plain background, hand about 50–70 cm from the camera, palm facing the camera.
4. Run `python scripts/bench_latency.py <photos folder> --live` and keep the printed table for the latency slide.

## Recording

Use the app's built-in recorder (`r` to start/stop). It saves `recordings/airchord_<time>.mp4` with the
processed audio, so what you hear is exactly what's in the file. As a backup, also run QuickTime
(File → New Screen Recording, choose the microphone under Options).

| time | what to do | what to say |
|---|---|---|
| 0:00–0:10 | Show the window, mode 2 (mix), fist = silence | "Air Chord Pad turns finger count into chords." |
| 0:10–0:30 | 1→2→3→4→5 fingers, hold each 2 s | name each chord: "C, D minor, F, G, A minor" |
| 0:30–0:40 | Press `s` (smoothing off), wiggle between 2 and 3, then `s` again | "Without smoothing the chord flickers; with it, it holds." |
| 0:40–1:15 | Press `3` (vocoder). Sing or speak a line while going C → G → Am → F | sing, e.g. "Let it be" melody on C G Am F |
| 1:15–1:30 | Tilt the hand about 45°, show it still reads | "The HaGRID-trained model handles tilted hands that broke our midterm rule." |

## After recording

Trim in QuickTime (Edit → Trim) and upload the .mp4 to Google Drive. Insert it in the Demo slide
(Insert → Video → Google Drive) and keep a copy on your laptop in case the venue Wi-Fi is slow.
