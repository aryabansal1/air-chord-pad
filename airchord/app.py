"""Live Air Chord Pad: webcam -> MediaPipe -> classifier -> smoothing -> chord -> audio.

Run:  python -m airchord.app            (wear headphones: the mic hears the speakers otherwise)
Keys: 1 synth only | 2 chord under voice | 3 vocoder | c classifier MLP/rule | s smoothing on/off
      r start/stop recording (video + audio to recordings/) | q or Esc quit
"""
import argparse
import csv
import subprocess
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np

from . import CHORD_NAMES
from .audio import AudioEngine, MODES
from .classifier import ChordClassifier
from .landmarks import count_fingers, to_array
from .smoothing import ChordSmoother
from .tracking import make_landmarker

ROOT = Path(__file__).resolve().parent.parent
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
               (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
               (17, 18), (18, 19), (19, 20)]
COLORS = {0: (90, 90, 90), 1: (60, 180, 255), 2: (90, 220, 120), 3: (255, 170, 60),
          4: (220, 90, 220), 5: (80, 80, 255)}


class Recorder:
    def __init__(self, engine, fps, size):
        out = ROOT / "recordings"
        out.mkdir(exist_ok=True)
        stem, i = time.strftime("airchord_%Y%m%d_%H%M%S"), 1
        self.base = out / stem
        while Path(str(self.base) + "_video.mp4").exists():  # two clips in the same second
            i += 1
            self.base = out / f"{stem}_{i}"
        self.video = cv2.VideoWriter(str(self.base) + "_video.mp4",
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.engine = engine
        if engine is not None:
            engine.recording = []
        self.t0 = time.perf_counter()
        self.n = 0

    def frame(self, img):
        self.video.write(img)
        self.n += 1

    def close(self, background=False):
        self.video.release()
        real_fps = self.n / max(time.perf_counter() - self.t0, 1e-6)
        v = str(self.base) + "_video.mp4"
        # Frames were written at the processing rate, not the camera's nominal fps.
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-r", f"{real_fps:.3f}", "-i", v]
        wav = None
        if self.engine is not None and self.engine.recording:
            audio = np.concatenate(self.engine.recording)
            self.engine.recording = None
            wav = str(self.base) + "_audio.wav"
            with wave.open(wav, "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(self.engine.sr)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            cmd += ["-i", wav, "-c:a", "aac", "-shortest"]
        final = str(self.base) + ".mp4"
        fallback = f"{v}{f' + {wav}' if wav else ''} (install ffmpeg to retime/merge)"

        def encode():
            try:
                subprocess.run(cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", final], check=True)
                return final
            except (OSError, subprocess.CalledProcessError):
                return fallback

        if not background:
            return encode()
        # Encoding a long clip takes seconds; keep the camera loop responsive.
        threading.Thread(target=lambda: print("Saved", encode())).start()
        return f"{final} (encoding in background)"


def draw(img, pts, raw, conf, chord, info):
    h, w = img.shape[:2]
    if pts is not None:
        P = [(int((1 - p[0]) * w), int(p[1] * h)) for p in pts]  # display is mirrored
        for a, b in CONNECTIONS:
            cv2.line(img, P[a], P[b], (255, 255, 255), 2)
        for p in P:
            cv2.circle(img, p, 4, COLORS[chord], -1)
    cv2.rectangle(img, (0, 0), (w, 92), (25, 25, 25), -1)
    cv2.putText(img, CHORD_NAMES[chord], (16, 70), cv2.FONT_HERSHEY_DUPLEX, 2.2, COLORS[chord], 3)
    raw_s = "no hand" if raw is None else f"raw {raw} ({conf:.2f})"
    cv2.putText(img, raw_s, (260, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
    cv2.putText(img, info, (260, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    # Legend of hand shapes along the bottom.
    for k in range(6):
        x = 10 + k * (w - 20) // 6
        sel = k == chord
        cv2.rectangle(img, (x, h - 44), (x + (w - 20) // 6 - 8, h - 8),
                      COLORS[k] if sel else (40, 40, 40), -1 if sel else 2)
        cv2.putText(img, f"{k}:{CHORD_NAMES[k] if k else 'off'}", (x + 8, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0) if sel else (220, 220, 220), 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--camera", default="0", help="camera index or a video file path")
    ap.add_argument("--mode", default="vocoder", choices=MODES)
    ap.add_argument("--classifier", default="mlp", choices=["mlp", "rule"])
    ap.add_argument("--window", type=int, default=5, help="smoothing window in frames")
    ap.add_argument("--need", type=int, default=3, help="votes needed to change chord")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no window (testing)")
    ap.add_argument("--input-device", default=None)
    ap.add_argument("--output-device", default=None)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--log", default=str(ROOT / "recordings" / "frames.csv"))
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(argv)

    src = int(a.camera) if a.camera.isdigit() else a.camera
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always process the newest frame
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {a.camera}. On macOS, allow camera access for "
                         "your terminal in System Settings > Privacy & Security > Camera.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    det = make_landmarker(num_hands=1, video=True)
    try:
        mlp = ChordClassifier()
    except FileNotFoundError:
        print("models/chord_mlp.npz not found (run scripts/train_classifier.py); using the rule")
        mlp = None
    smoother = ChordSmoother(window=a.window, need=a.need)
    use_mlp, smoothing = a.classifier == "mlp" and mlp is not None, True

    engine = None
    if not a.no_audio:
        engine = AudioEngine(mode=a.mode)
        lat = engine.start(_dev(a.input_device), _dev(a.output_device))
        print(f"Audio running, PortAudio latency in {lat[0]*1000:.1f} ms, out {lat[1]*1000:.1f} ms, "
              f"block {engine.block / engine.sr * 1000:.1f} ms")

    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    logf = open(a.log, "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t", "raw", "conf", "chord", "classifier", "smoothing", "capture_ms", "track_ms",
                  "classify_ms", "frame_ms"])

    import mediapipe as mp
    rec, n, t_start, ts_ms = None, 0, time.perf_counter(), 0
    stage = np.zeros(3)
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        t1 = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts_ms = max(ts_ms + 1, int((t1 - t_start) * 1000))
        res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        t2 = time.perf_counter()
        pts, raw, conf = None, None, 0.0
        if res.hand_landmarks:
            pts = to_array(res.hand_landmarks[0])
            h, w = frame.shape[:2]
            if use_mlp:
                raw, conf = mlp.predict(pts, w, h)
            else:
                raw, conf = count_fingers(pts, w, h), 1.0
        chord = smoother.update(raw, conf) if smoothing else (raw if raw is not None else 0)
        if engine is not None:
            engine.set_chord(chord)
        t3 = time.perf_counter()
        ms = np.array([t1 - t0, t2 - t1, t3 - t2]) * 1000
        stage = ms if n == 0 else 0.9 * stage + 0.1 * ms
        log.writerow([f"{t3 - t_start:.4f}", "" if raw is None else raw, f"{conf:.3f}", chord,
                      "mlp" if use_mlp else "rule", int(smoothing), *(f"{x:.2f}" for x in ms),
                      f"{(t3 - t0) * 1000:.2f}"])
        n += 1

        if not a.headless or rec is not None:
            view = cv2.flip(frame, 1)
            mode = engine.mode if engine else "no audio"
            info = (f"{mode} | {'MLP' if use_mlp else 'rule'} | smooth {'on' if smoothing else 'off'}"
                    f" | track {stage[1]:.0f} ms | cls {stage[2]:.1f} ms")
            draw(view, pts, raw, conf, chord, info + (" | REC" if rec else ""))
            if rec is not None:
                rec.frame(view)
        if not a.headless:
            cv2.imshow("Air Chord Pad", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("1"), ord("2"), ord("3")) and engine is not None:
                engine.set_mode(MODES[key - ord("1")])
            elif key == ord("c"):
                use_mlp = not use_mlp
            elif key == ord("s"):
                smoothing = not smoothing
            elif key == ord("r"):
                if rec is None:
                    rec = Recorder(engine, fps, (view.shape[1], view.shape[0]))
                    print("Recording...")
                else:
                    print("Saving", rec.close(background=True))
                    rec = None
        if a.max_frames and n >= a.max_frames:
            break

    if rec is not None:
        print("Saved", rec.close())
    cap.release()
    logf.close()
    cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t_start
    print(f"{n} frames in {elapsed:.1f} s ({n / max(elapsed, 1e-9):.1f} fps). Frame log: {a.log}")
    if engine is not None:
        engine.stop()
        if engine.change_latency_ms:
            print(f"Chord request -> audio block: median {np.median(engine.change_latency_ms):.1f} ms")


def _dev(x):
    return int(x) if x is not None and str(x).isdigit() else x


if __name__ == "__main__":
    main()
