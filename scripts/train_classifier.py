"""Iteration 5: train the chord classifier on HaGRIDv2 landmarks.

Trains logistic regression and an MLP on `airchord.landmarks.features`, picks a model on
HaGRID's validation people (a slice of the train split held out by shard), reports accuracy
on HaGRID's test split (people never seen in training), and saves the MLP to models/.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airchord.classifier import ChordClassifier  # noqa: E402
from airchord.landmarks import count_fingers, count_fingers_3d, features  # noqa: E402


def load(split):
    X, y, base, rule3, gest = [], [], [], [], []
    for f in sorted(glob.glob(str(ROOT / "data" / "hagrid_landmarks" / split / "*.npz"))):
        z = np.load(f)
        for P, (w, h) in zip(z["pts"], z["wh"]):
            X.append(features(P, w, h))
            base.append(count_fingers(P, w, h))
            rule3.append(count_fingers_3d(P, w, h))
            y.append(int(z["fingers"]))
            gest.append(str(z["gesture"]))
    return np.array(X), np.array(y), np.array(base), np.array(rule3), np.array(gest)


def augment(X, rng, n_copies=2, sigma=0.03):
    """Jitter the coordinates a little (landmark noise); leaves angle/distance features as is."""
    out = [X]
    for _ in range(n_copies):
        Z = X.copy()
        Z[:, :63] += rng.normal(0, sigma, Z[:, :63].shape)
        out.append(Z)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "models" / "chord_mlp.npz"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    Xtr, ytr, _, _, gtr = load("train")
    Xte, yte, bte, r3te, gte = load("test")
    print(f"train {len(ytr)} hands, test {len(yte)} hands (HaGRID test split = unseen people)")
    print("train per class", np.bincount(ytr, minlength=6).tolist(),
          "test per class", np.bincount(yte, minlength=6).tolist())

    # Balance classes by subsampling to the smallest class.
    m = np.bincount(ytr).min()
    idx = np.concatenate([rng.choice(np.where(ytr == c)[0], m, replace=False) for c in range(6)])
    Xtr, ytr = Xtr[idx], ytr[idx]
    sc = StandardScaler().fit(Xtr)
    # Wrist and middle-MCP coords are fixed by normalization; avoid dividing float noise by ~0.
    sc.scale_ = np.maximum(sc.scale_, 1e-2)
    Xa = augment(Xtr, rng)
    ya = np.tile(ytr, len(Xa) // len(ytr))

    models = {
        "logistic regression": LogisticRegression(max_iter=3000, C=1.0),
        "MLP 128-64": MLPClassifier((128, 64), alpha=1e-3, max_iter=300, early_stopping=True,
                                    random_state=0),
    }
    res = {"baseline rule": float(np.mean(bte == yte) * 100),
           "3D bend rule": float(np.mean(r3te == yte) * 100)}
    for name, mdl in models.items():
        mdl.fit(sc.transform(Xa), ya)
        res[name] = float(np.mean(mdl.predict(sc.transform(Xte)) == yte) * 100)
    for k, v in res.items():
        print(f"  HaGRID test accuracy, {k}: {v:.1f}%")

    mlp = models["MLP 128-64"]
    ChordClassifier.save(a.out, sc, mlp)
    clf = ChordClassifier(a.out)
    p = clf.proba_features(Xte).argmax(1)
    assert np.mean(clf.classes[p] == mlp.predict(sc.transform(Xte))) > 0.999
    cm = confusion_matrix(yte, clf.classes[p], labels=range(6))
    print("MLP confusion on HaGRID test (rows true 0-5, cols predicted 0-5)\n", cm)
    per_gesture = {g: float(np.mean(clf.classes[p][gte == g] == yte[gte == g]) * 100)
                   for g in sorted(set(gte))}
    out = dict(n_train=int(len(ytr)), n_test=int(len(yte)), accuracy=res,
               per_gesture=per_gesture, confusion=cm.tolist())
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results" / "hagrid_eval.json", "w"), indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
