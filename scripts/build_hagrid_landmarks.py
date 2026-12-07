"""Download HaGRIDv2 512px shards for the gestures we use and run MediaPipe on them.

The official HaGRIDv2 annotation server (sbercloud, Moscow) was unreachable, so instead of its
precomputed landmarks we take the Hugging Face mirror `testdummyvt/hagRIDv2_512px` (images,
sorted by gesture) and run the same MediaPipe HandLandmarker the live app uses. HaGRID's
train / test split is by person, so testing on the test split measures new users.

Usage: python scripts/build_hagrid_landmarks.py --split train --shards-per-gesture 6
"""
import argparse
import collections
import io
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airchord.tracking import make_landmarker  # noqa: E402

REPO = "datasets/testdummyvt/hagRIDv2_512px/data"
HAGRID = {2: "fist", 3: "four", 15: "one", 16: "palm", 17: "peace", 21: "stop",
          24: "three", 25: "three2", 26: "three3", 31: "two_up"}
TO_FINGERS = {"fist": 0, "one": 1, "peace": 2, "two_up": 2, "three": 3, "three2": 3, "three3": 3,
              "four": 4, "palm": 5, "stop": 5}
N_CLASSES = 34


_LABELS = {}


def shard_labels(fs, path):
    """Labels present in a shard, read from the parquet footer statistics (a few KB)."""
    if path not in _LABELS:
        import pyarrow.parquet as pq
        with fs.open(path, "rb", block_size=1 << 16) as fh:
            md = pq.ParquetFile(fh).metadata
            col = md.schema.names.index("label")
            st = [md.row_group(i).column(col).statistics for i in range(md.num_row_groups)]
            _LABELS[path] = {v for s in st for v in range(s.min, s.max + 1)}
    return _LABELS[path]


def pick_shards(split, per_gesture):
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(f for f in fs.ls(f"{REPO}/{split}", detail=False) if f.endswith(".parquet"))
    n = len(files)
    chosen = collections.defaultdict(list)
    for lab in HAGRID:
        i = int((lab + 0.5) * n / N_CLASSES)
        seen = shard_labels(fs, files[i])
        while lab not in seen:  # walk toward the gesture (shards are sorted by label)
            i += 1 if max(seen) < lab else -1
            seen = shard_labels(fs, files[i])
        lo = hi = i
        while len(chosen[lab]) < per_gesture:
            for j in (hi, lo):
                if j not in chosen[lab] and lab in shard_labels(fs, files[j]):
                    chosen[lab].append(j)
            lo, hi = max(lo - 1, 0), min(hi + 1, n - 1)
            if lab not in shard_labels(fs, files[lo]) and lab not in shard_labels(fs, files[hi]):
                break
        chosen[lab] = chosen[lab][:per_gesture]
    return files, chosen


def pick_hand(res):
    """HaGRID photos often show both hands; the gesturing hand is the one held higher."""
    if not res.hand_landmarks:
        return None
    best = min(range(len(res.hand_landmarks)), key=lambda k: res.hand_landmarks[k][0].y)
    return np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[best]], dtype=np.float32)


def run_shard(args):
    path, lab, out = args
    if os.path.exists(out):
        return out
    import mediapipe as mp
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image
    with HfFileSystem().open(path, "rb") as fh:
        t = pq.read_table(fh)
    labels = t.column("label").to_pylist()
    imgs = t.column("image").to_pylist()
    det = make_landmarker(num_hands=2)
    pts, wh, found = [], [], 0
    for L, im in zip(labels, imgs):
        if L != lab:
            continue
        rgb = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
        P = pick_hand(det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)))
        if P is not None:
            pts.append(P)
            wh.append(rgb.shape[1::-1])
            found += 1
    np.savez(out, pts=np.array(pts).reshape(-1, 21, 3), wh=np.array(wh).reshape(-1, 2),
             gesture=HAGRID[lab], fingers=TO_FINGERS[HAGRID[lab]],
             n_images=sum(L == lab for L in labels))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test", "val"])
    ap.add_argument("--shards-per-gesture", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "data" / "hagrid_landmarks"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    out = Path(a.out) / a.split
    out.mkdir(parents=True, exist_ok=True)
    files, chosen = pick_shards(a.split, a.shards_per_gesture)
    jobs = [(files[j], lab, str(out / f"{HAGRID[lab]}_{j:05d}.npz"))
            for lab, js in chosen.items() for j in js]
    print(f"{len(jobs)} shards:", {HAGRID[k]: v for k, v in chosen.items()}, flush=True)
    with Pool(a.workers) as pool:
        for i, f in enumerate(pool.imap_unordered(run_shard, jobs), 1):
            z = np.load(f)
            print(f"[{i}/{len(jobs)}] {Path(f).name}: {len(z['pts'])}/{int(z['n_images'])} hands",
                  flush=True)


if __name__ == "__main__":
    main()
