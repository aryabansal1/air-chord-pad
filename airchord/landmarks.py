"""Hand-landmark features and the hand-written finger-count rules (baseline and iteration 3).

Landmarks are 21 points (x, y, z) in MediaPipe's normalized image coordinates:
x and y in [0, 1] of image width / height, z roughly on the same scale as x.
"""
import numpy as np

FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (tip, middle joint) for index..pinky
FINGER_JOINTS = [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]  # knuckle, middle joint, tip
THUMB_JOINTS = (2, 3, 4)
FINGER_MAX_BEND, THUMB_MAX_BEND = 60.0, 35.0


def to_array(lm):
    """MediaPipe landmark list (objects with .x/.y/.z) or array-like -> (21, 3) float array."""
    if isinstance(lm, np.ndarray):
        return lm.astype(np.float64).reshape(21, 3)
    if len(lm) and hasattr(lm[0], "x"):
        return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)
    return np.asarray(lm, dtype=np.float64).reshape(21, 3)


def to_pixels(pts, w, h):
    """Normalized -> pixel units, so x and y share a scale (z uses width, as MediaPipe does)."""
    return pts * np.array([w, h, w], dtype=np.float64)


def count_fingers(pts, w=1.0, h=1.0):
    """Baseline rule: a finger is raised when its tip is farther from the wrist than its middle joint.
    The thumb bends sideways, so it is compared against the pinky knuckle instead."""
    P = to_pixels(to_array(pts), w, h)[:, :2]
    d = lambda a, b: float(np.hypot(*(P[a] - P[b])))
    n = sum(d(t, 0) > d(p, 0) for t, p in FINGERS)
    return int(n + (d(4, 17) > d(3, 17)))


def _bend(P, a, b, c):
    u, v = P[b] - P[a], P[c] - P[b]
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def bends(pts, w=1.0, h=1.0):
    """Bend angle in degrees at the middle joint of index..pinky, then the thumb. 0 = straight."""
    P = to_pixels(to_array(pts), w, h)
    return [_bend(P, *j) for j in FINGER_JOINTS] + [_bend(P, *THUMB_JOINTS)]


def count_fingers_3d(pts, w=1.0, h=1.0):
    """Iteration 3 rule: count fingers whose 3D bend is below a threshold."""
    b = bends(pts, w, h)
    return int(sum(x < FINGER_MAX_BEND for x in b[:4]) + (b[4] < THUMB_MAX_BEND))


def normalize(pts, w=1.0, h=1.0):
    """Wrist at the origin, scaled by palm size (wrist to middle knuckle), rotated so the palm
    points up, and mirrored so the index knuckle is always left of the pinky knuckle. Left and
    right hands then look alike without needing a handedness label."""
    P = to_pixels(to_array(pts), w, h)
    P = P - P[0]
    scale = np.linalg.norm(P[9, :2]) + 1e-9
    P = P / scale
    # Rotate in the image plane so the wrist -> middle knuckle axis points straight up (-y).
    ang = np.arctan2(P[9, 0], -P[9, 1])
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])  # rotate by -ang: middle MCP straight up
    P = P @ R.T
    # Mirror so the index knuckle is always on the -x side of the pinky knuckle.
    if P[5, 0] > P[17, 0]:
        P[:, 0] *= -1
    return P


def features(pts, w=1.0, h=1.0):
    """Classifier input: 63 normalized coordinates + 5 bend angles / 90 + 10 fingertip distances."""
    P = normalize(pts, w, h)
    b = np.array(bends(pts, w, h)) / 90.0
    tips = P[[4, 8, 12, 16, 20]]
    iu = np.triu_indices(5, 1)
    tipd = np.linalg.norm(tips[:, None] - tips[None], axis=-1)[iu]
    return np.concatenate([P.ravel(), b, tipd]).astype(np.float32)


N_FEATURES = 63 + 5 + 10
