"""Latency budget, stage by stage.

Vision: times MediaPipe tracking + classifier + smoothing on our photos (or any image folder).
Audio: times one audio block of each mode (must be well under the block period to run live)
and, with --live, opens the sound card to report the real input/output buffer latency.
Run it on the performance laptop: python scripts/bench_latency.py <photos> --live
"""
import argparse
import glob
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airchord.audio import AudioEngine, MODES  # noqa: E402
from airchord.classifier import ChordClassifier  # noqa: E402
from airchord.landmarks import to_array  # noqa: E402
from airchord.smoothing import ChordSmoother  # noqa: E402
from airchord.tracking import make_landmarker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", help="image folder (searched recursively for .jpg/.png)")
    ap.add_argument("--live", action="store_true", help="also open the audio device")
    ap.add_argument("--camera-fps", type=float, default=30.0)
    a = ap.parse_args()
    import cv2
    import mediapipe as mp
    paths = sorted(glob.glob(os.path.join(a.photos, "**", "*.jpg"), recursive=True) +
                   glob.glob(os.path.join(a.photos, "**", "*.png"), recursive=True))
    det = make_landmarker(num_hands=1, video=True)
    clf, sm = ChordClassifier(), ChordSmoother()
    imgs = [cv2.cvtColor(cv2.resize(cv2.imread(p), (640, 480)), cv2.COLOR_BGR2RGB) for p in paths]
    track, cls = [], []
    ts = 0
    for rep in range(3):
        for rgb in imgs:
            ts += 33
            t0 = time.perf_counter()
            res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            t1 = time.perf_counter()
            if res.hand_landmarks:
                lab, c = clf.predict(to_array(res.hand_landmarks[0]), 640, 480)
                sm.update(lab, c)
            t2 = time.perf_counter()
            track.append((t1 - t0) * 1000)
            cls.append((t2 - t1) * 1000)
    track, cls = np.array(track[len(imgs):]), np.array(cls[len(imgs):])  # drop warm-up pass

    eng = AudioEngine()
    block_ms = eng.block / eng.sr * 1000
    audio = {}
    rng = np.random.default_rng(0)
    for mode in MODES:
        eng.set_mode(mode)
        eng.cpu_ms.clear()
        for i in range(2000):
            if i % 200 == 0:
                eng.set_chord(1 + (i // 200) % 5)
            eng.process(0.1 * rng.standard_normal(eng.block))
        audio[mode] = float(np.median(eng.cpu_ms[100:]))

    frame_ms = 1000 / a.camera_fps
    smooth_delay = (3 - 1) * frame_ms  # need=3 votes: two extra frames after the first
    out = dict(machine=f"{platform.system()} {platform.machine()} {platform.processor()}",
               track_ms_median=float(np.median(track)), track_ms_p95=float(np.percentile(track, 95)),
               classify_ms_median=float(np.median(cls)), audio_block_ms=block_ms,
               audio_cpu_ms=audio, camera_frame_ms=frame_ms, smoothing_delay_ms=smooth_delay)
    if a.live:
        lat = eng.start()
        time.sleep(1.0)
        eng.stop()
        out["device_latency_ms"] = dict(input=lat[0] * 1000, output=lat[1] * 1000)

    print(f"Machine: {out['machine']}")
    print("| Stage | Time |")
    print("| --- | --- |")
    print(f"| Camera frame interval at {a.camera_fps:.0f} fps (worst-case wait) | {frame_ms:.1f} ms |")
    print(f"| MediaPipe tracking (median / p95) | {out['track_ms_median']:.1f} / "
          f"{out['track_ms_p95']:.1f} ms |")
    print(f"| Classifier + smoothing | {out['classify_ms_median']:.2f} ms |")
    print(f"| Smoothing wait (3 of 5 votes) | {smooth_delay:.0f} ms |")
    print(f"| Audio block ({eng.block} samples @ {eng.sr} Hz) | {block_ms:.1f} ms |")
    for m, v in audio.items():
        print(f"| Audio compute per block, {m} | {v:.2f} ms ({v / block_ms * 100:.0f}% of block) |")
    if a.live:
        d = out["device_latency_ms"]
        print(f"| Sound card input / output buffer | {d['input']:.1f} / {d['output']:.1f} ms |")
        voice = d["input"] + d["output"]
        print(f"| Voice path (mic -> speaker) | {voice:.1f} ms |")
    chord_path = frame_ms + out["track_ms_median"] + out["classify_ms_median"] + smooth_delay + \
        block_ms + out.get("device_latency_ms", {}).get("output", block_ms)
    print(f"| Chord change, hand -> sound (estimate) | {chord_path:.0f} ms |")
    out["chord_path_ms"] = chord_path
    tag = "live" if a.live else "offline"
    json.dump(out, open(ROOT / "results" / f"latency_{platform.system().lower()}_{tag}.json", "w"),
              indent=2)


if __name__ == "__main__":
    main()
