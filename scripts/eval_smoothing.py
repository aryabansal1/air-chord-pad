"""Flicker vs delay tradeoff of the chord smoother.

Two inputs:
  * default: a simulated performance. A player holds a random chord sequence (1.5-3 s per
    chord, 30 fps). Each frame's raw label is drawn from the HaGRID-test confusion matrix of
    the MLP (results/hagrid_eval.json), with errors arriving in bursts (mean 2 frames) like real tracking
    glitches. Plus a 100 ms transition where the hand is between shapes.
  * --log recordings/frames.csv: a live session logged by the app (raw labels as recorded).
    Without ground truth, it reports how many chord changes smoothing removes.
Reports, for each (window, need): false chord changes per minute and mean added delay.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airchord.smoothing import ChordSmoother  # noqa: E402

FPS = 30
SETTINGS = [(1, 1), (3, 2), (5, 3), (7, 4), (9, 5), (15, 8)]


def simulate(conf_matrix, seconds=600, seed=0, mean_burst=2.0):
    rng = np.random.default_rng(seed)
    P = np.array(conf_matrix, dtype=float)
    P = P / P.sum(1, keepdims=True)
    truth, raw, t = [], [], 0
    cur = int(rng.integers(0, 6))
    while t < seconds * FPS:
        hold = int(rng.uniform(1.5, 3.0) * FPS)
        trans = int(0.1 * FPS)
        nxt = int(rng.choice([c for c in range(6) if c != cur]))
        for i in range(hold):
            truth.append(cur)
        for i in range(trans):  # hand between shapes: either label (or a wrong one)
            truth.append(nxt)
        cur = nxt
        t += hold + trans
    truth = np.array(truth)
    i = 0
    while i < len(truth):  # errors arrive in bursts of correlated frames (geometric, mean 2)
        lab = int(rng.choice(6, p=P[truth[i]]))
        n = int(rng.geometric(1 / mean_burst)) if lab != truth[i] else 1
        raw.extend([lab] * min(n, len(truth) - i))
        i += n
    return truth, np.array(raw[:len(truth)])


def changes(x):
    return int(np.sum(x[1:] != x[:-1]))


def run(raw, window, need):
    s = ChordSmoother(window=window, need=need, min_conf=0.0)
    return np.array([s.update(None if r is None or r < 0 else int(r)) for r in raw])


def delays(truth, out):
    """Frames from each true chord change until the output shows that chord."""
    d = []
    idx = np.where(truth[1:] != truth[:-1])[0] + 1
    for k, i in enumerate(idx):
        end = idx[k + 1] if k + 1 < len(idx) else len(truth)
        hit = np.where(out[i:end] == truth[i])[0]
        if len(hit):
            d.append(hit[0])
    return np.array(d) * 1000 / FPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="frames.csv from a live session")
    a = ap.parse_args()
    rows = []
    if a.log:
        import csv
        raw = [int(r["raw"]) if r["raw"] else -1 for r in csv.DictReader(open(a.log))]
        minutes = len(raw) / FPS / 60
        print(f"{len(raw)} frames ({minutes:.1f} min) from {a.log}")
        for w, n in SETTINGS:
            out = run(raw, w, n)
            print(f"  window {w:2d} need {n}: {changes(out) / minutes:6.1f} chord changes/min")
        return
    cm = json.load(open(ROOT / "results" / "hagrid_eval.json"))["confusion"]
    truth, raw = simulate(cm)
    minutes = len(truth) / FPS / 60
    true_changes = changes(truth)
    print(f"Simulated {minutes:.0f} min at {FPS} fps, {true_changes} real chord changes, "
          f"raw per-frame accuracy {np.mean(raw == truth) * 100:.1f}%")
    print("| Window (frames) | Votes needed | Extra chord changes / min | Mean chord-change delay |")
    print("| --- | --- | --- | --- |")
    for w, n in SETTINGS:
        out = run(raw, w, n)
        extra = (changes(out) - true_changes) / minutes
        d = delays(truth, out)
        rows.append(dict(window=w, need=n, flicker_per_min=extra, delay_ms=float(d.mean()),
                         frame_acc=float(np.mean(out == truth) * 100)))
        print(f"| {w} | {n} | {extra:.1f} | {d.mean():.0f} ms |")
    json.dump(rows, open(ROOT / "results" / "smoothing_eval.json", "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot([r["delay_ms"] for r in rows], [r["flicker_per_min"] for r in rows], "o-")
    for r in rows:
        ax.annotate(f"{r['window']}/{r['need']}", (r["delay_ms"], r["flicker_per_min"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("mean added chord-change delay (ms)")
    ax.set_ylabel("false chord changes per minute")
    ax.set_title("Smoothing: flicker vs delay (window/votes)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "smoothing_tradeoff.png", dpi=130)


if __name__ == "__main__":
    main()
