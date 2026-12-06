"""Render the three audio modes offline from a voice WAV and a chord sequence.

Lets you hear (and put on a slide) what each mode does without a live mic, and checks that the
engine keeps up: it reports compute time per block against the block period.
Usage: python scripts/render_demo_audio.py voice.wav --chords 1,4,5,3 --seconds-per-chord 2
"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airchord import CHORD_NAMES  # noqa: E402
from airchord.audio import AudioEngine, MODES, SR  # noqa: E402


def read_wav(path):
    with wave.open(str(path)) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype={2: np.int16, 4: np.int32}[sw])
    x = x.reshape(-1, ch).mean(1) / float(2 ** (8 * sw - 1))
    if sr != SR:
        x = resample_poly(x, SR, sr)
    return x / (np.abs(x).max() + 1e-9) * 0.5


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("voice")
    ap.add_argument("--chords", default="1,4,5,3")
    ap.add_argument("--seconds-per-chord", type=float, default=2.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "audio"))
    a = ap.parse_args()
    voice = read_wav(a.voice)
    seq = [int(c) for c in a.chords.split(",")]
    chord_at = lambda t: seq[int(t // a.seconds_per_chord) % len(seq)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("chords:", " ".join(CHORD_NAMES[c] for c in seq))
    for mode in MODES:
        eng = AudioEngine(mode=mode)
        y = eng.render_offline(voice, chord_at)
        write_wav(out / f"{mode}.wav", y)
        blk = eng.block / eng.sr * 1000
        print(f"{mode:8s} -> {out / (mode + '.wav')}  compute {np.median(eng.cpu_ms):.2f} ms "
              f"per {blk:.1f} ms block")


if __name__ == "__main__":
    main()
