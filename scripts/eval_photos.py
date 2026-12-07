"""Score every iteration on our own webcam photos (same photos as the midterm table).

Photos are laid out as <dir>/<fingers>/<member>_<condition>_bNN_MM.jpg (the Colab notebook's
layout). Iterations 1-4 are re-run exactly as in the midterm notebook; iteration 5 is the
HaGRID-trained MLP, which never saw these photos.
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airchord.classifier import ChordClassifier  # noqa: E402
from airchord.landmarks import count_fingers, count_fingers_3d, to_array  # noqa: E402
from airchord.tracking import make_landmarker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", help="folder with 0..5 subfolders")
    ap.add_argument("--figure", default=str(ROOT / "results" / "photos_iteration5.png"))
    a = ap.parse_args()
    import mediapipe as mp
    det = make_landmarker(num_hands=1)
    clf = ChordClassifier()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.photos, "[0-5]", "*.jpg"))):
        m = re.match(r"(.+?)_(.+)_b(\d+)_\d+\.jpg$", os.path.basename(path))
        img = mp.Image.create_from_file(path)
        res = det.detect(img)
        r = dict(path=path, true=int(Path(path).parent.name), condition=m.group(2),
                 tilted="tilt" in m.group(2), base=None, it3=None, it5=None, conf=None)
        if res.hand_landmarks:
            P = to_array(res.hand_landmarks[0])
            r["pts"] = P
            r["base"] = count_fingers(P, img.width, img.height)
            r["it3"] = count_fingers_3d(P, img.width, img.height)
            r["it5"], r["conf"] = clf.predict(P, img.width, img.height)
        rows.append(r)

    def acc(sub, k):
        return 100.0 * np.mean([r[k] == r["true"] for r in sub]) if sub else float("nan")

    tilt = [r for r in rows if r["tilted"]]
    flat = [r for r in rows if not r["tilted"]]
    det_rate = 100.0 * np.mean([r["base"] is not None for r in rows])
    out = {k: dict(all=acc(rows, k), flat=acc(flat, k), tilted=acc(tilt, k))
           for k in ("base", "it3", "it5")}
    out["detection"] = det_rate
    out["n"] = len(rows)
    print(f"{len(rows)} photos ({len(tilt)} tilted), hand detected in {det_rate:.1f}%")
    for k, name in (("base", "baseline rule"), ("it3", "It. 3 3D bend rule"),
                    ("it5", "It. 5 HaGRID MLP")):
        print(f"  {name:22s} all {out[k]['all']:5.1f}%  flat {out[k]['flat']:5.1f}%  "
              f"tilted {out[k]['tilted']:5.1f}%")
    cols = list(range(6)) + [None]
    print("It. 5 confusion (rows true, cols predicted, - = no hand)")
    print("true " + "".join(f"{'-' if c is None else c:>5}" for c in cols))
    cm = []
    for t in range(6):
        row = [sum(r["true"] == t and r["it5"] == c for r in rows) for c in cols]
        cm.append(row)
        print(f"{t:>4} " + "".join(f"{x:>5}" for x in row))
    out["it5_confusion"] = cm
    Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.figure).with_suffix(".json"), "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [r for r in rows if r["tilted"]][::3][:6]
    fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3.4))
    for ax, r in zip(np.atleast_1d(axes), show):
        im = plt.imread(r["path"])
        ax.imshow(im)
        if "pts" in r:
            ax.scatter(r["pts"][:, 0] * im.shape[1], r["pts"][:, 1] * im.shape[0], s=6, c="red")
        ok = "OK" if r["it5"] == r["true"] else "X"
        ax.set_title(f"true {r['true']} | rule {r['base']} | MLP {r['it5']} {ok}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(a.figure, dpi=110)
    print("saved", a.figure)


if __name__ == "__main__":
    main()
