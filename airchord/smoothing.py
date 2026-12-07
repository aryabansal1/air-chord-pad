"""Temporal smoothing so the chord does not flicker between frames.

A new chord is only accepted once it wins `need` of the last `window` frames. Frames with
low classifier confidence or no hand vote for "keep the current chord". With window=1 the
smoother passes every raw label straight through.
"""
from collections import Counter, deque


class ChordSmoother:
    def __init__(self, window=5, need=3, min_conf=0.5, hold_no_hand=8):
        self.window, self.need, self.min_conf = window, need, min_conf
        self.hold_no_hand = hold_no_hand
        self.hist = deque(maxlen=window)
        self.current = 0
        self.missing = 0

    def update(self, label, conf=1.0):
        """Feed one frame's raw label (None = no hand). Returns the smoothed chord label."""
        if label is None:
            self.missing += 1
            if self.missing >= self.hold_no_hand:
                self.current = 0
                self.hist.clear()
            return self.current
        self.missing = 0
        self.hist.append(label if conf >= self.min_conf else None)
        votes = Counter(x for x in self.hist if x is not None)
        if votes:
            top, n = votes.most_common(1)[0]
            if top != self.current and n >= min(self.need, self.window):
                self.current = top
        return self.current
