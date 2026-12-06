"""Spectrograms of the voice input and the three audio modes (for the slides)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from render_demo_audio import read_wav  # noqa: E402
from airchord.audio import SR  # noqa: E402

src = sys.argv[1]
d = ROOT / "results" / "audio"
tracks = [("voice in", read_wav(src))] + [(m, read_wav(d / f"{m}.wav")) for m in
                                          ("synth", "mix", "vocoder")]
fig, ax = plt.subplots(len(tracks), 1, figsize=(10, 7), sharex=True)
for a, (name, x) in zip(ax, tracks):
    a.specgram(x[: 8 * SR] + 1e-6 * np.random.default_rng(0).standard_normal(8 * SR), NFFT=1024, Fs=SR, noverlap=768, cmap="magma", vmin=-120)
    a.set_ylim(0, 4000), a.set_ylabel("Hz"), a.set_title(name, loc="left", fontsize=10)
for t, c in zip(range(0, 8, 2), ["C", "G", "Am", "F"]):
    ax[0].text(t + 0.05, 3500, c, color="w", fontsize=11, weight="bold")
ax[-1].set_xlabel("seconds (chord changes every 2 s: C, G, Am, F)")
fig.tight_layout()
fig.savefig(ROOT / "results" / "audio_modes.png", dpi=130)
print("saved results/audio_modes.png")
