"""Chord classifier: a small MLP trained on HaGRIDv2 hand landmarks (iteration 5).

Weights are stored as a plain .npz (scaler + layer matrices) so inference needs only NumPy
and the model file does not depend on the scikit-learn version.
"""
from pathlib import Path

import numpy as np

from .landmarks import features

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "chord_mlp.npz"


class ChordClassifier:
    def __init__(self, path=DEFAULT_MODEL):
        z = np.load(path)
        self.mean, self.scale = z["mean"], z["scale"]
        n = int(z["n_layers"])
        self.W = [z[f"W{i}"] for i in range(n)]
        self.b = [z[f"b{i}"] for i in range(n)]
        self.classes = z["classes"]

    @staticmethod
    def save(path, scaler, mlp):
        arrs = dict(mean=scaler.mean_, scale=scaler.scale_, n_layers=len(mlp.coefs_),
                    classes=mlp.classes_)
        for i, (W, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
            arrs[f"W{i}"], arrs[f"b{i}"] = W, b
        np.savez(path, **arrs)

    def proba_features(self, X):
        h = (np.atleast_2d(X) - self.mean) / self.scale
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            with np.errstate(all="ignore"):  # numpy+Accelerate on macOS warns spuriously in matmul
                h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
        h = h - h.max(axis=1, keepdims=True)
        e = np.exp(h)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, pts, w=1.0, h=1.0):
        """Return (finger_count, confidence) for one hand."""
        p = self.proba_features(features(pts, w, h))[0]
        k = int(np.argmax(p))
        return int(self.classes[k]), float(p[k])
