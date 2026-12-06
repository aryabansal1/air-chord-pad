"""Pipeline diagram for the slides."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
steps = [("Webcam", "OpenCV\n640x480, 30 fps"), ("MediaPipe", "21 hand\nlandmarks"),
         ("Features", "normalized pts,\nbend angles, tip dists"), ("MLP", "trained on\nHaGRIDv2"),
         ("Smoother", "majority vote\n3 of 5 frames"), ("Audio", "synth / mix /\nvocoder")]
fig, ax = plt.subplots(figsize=(13, 2.6))
ax.set_xlim(0, len(steps) * 2.2), ax.set_ylim(0, 2.4), ax.axis("off")
for i, (title, sub) in enumerate(steps):
    x = i * 2.2 + 0.1
    ax.add_patch(FancyBboxPatch((x, 0.35), 1.8, 1.7, boxstyle="round,pad=0.05",
                                fc="#1f3b73" if i in (3, 4, 5) else "#4a6fa5", ec="none"))
    ax.text(x + 0.9, 1.6, title, ha="center", va="center", color="w", fontsize=15, weight="bold")
    ax.text(x + 0.9, 0.9, sub, ha="center", va="center", color="w", fontsize=10.5)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 2.15, 1.2), xytext=(x + 1.9, 1.2),
                    arrowprops=dict(arrowstyle="-|>", color="#333", lw=2))
ax.text(len(steps) * 2.2 - 0.1, 0.05, "mic -> vocoder modulator", ha="right", fontsize=10,
        color="#333", style="italic")
fig.tight_layout()
fig.savefig(ROOT / "results" / "pipeline.png", dpi=150, transparent=True)
print("saved results/pipeline.png")
