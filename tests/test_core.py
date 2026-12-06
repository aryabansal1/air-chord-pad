import numpy as np
import pytest

from airchord.audio import BLOCK, AudioEngine, CHORDS, SawBank, SR
from airchord.landmarks import N_FEATURES, count_fingers, features, normalize
from airchord.smoothing import ChordSmoother


def synthetic_hand(raised):
    """Flat hand, palm to camera, normalized image coords. Raises index..pinky in order, then thumb."""
    P = np.zeros((21, 3))
    P[0] = [0.5, 0.8, 0]
    for i, (k, x) in enumerate({5: 0.44, 9: 0.5, 13: 0.56, 17: 0.62}.items()):
        P[k] = [x, 0.6, 0]
        if i < min(raised, 4):
            P[k + 1], P[k + 2], P[k + 3] = [x, 0.5, 0], [x, 0.43, 0], [x, 0.37, 0]
        else:  # curled back toward the wrist
            P[k + 1], P[k + 2], P[k + 3] = [x, 0.55, 0], [x, 0.62, 0], [x, 0.66, 0]
    P[1], P[2] = [0.42, 0.75, 0], [0.38, 0.7, 0]
    if raised == 5:
        P[3], P[4] = [0.33, 0.65, 0], [0.28, 0.6, 0]
    else:  # thumb folded across the palm
        P[3], P[4] = [0.42, 0.66, 0], [0.48, 0.66, 0]
    return P


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_baseline_rule_counts_synthetic_hand(n):
    assert count_fingers(synthetic_hand(n), 640, 480) == n


def test_features_shape_and_invariance():
    P = synthetic_hand(3)
    f = features(P, 640, 480)
    assert f.shape == (N_FEATURES,)
    Q = P.copy()
    Q[:, :2] = (Q[:, :2] - 0.5) * 0.5 + 0.3  # move and shrink the hand in the image
    Q[:, 2] *= 0.5
    assert np.allclose(features(Q, 640, 480), f, atol=1e-4)
    M = P.copy()
    M[:, 0] = 1 - M[:, 0]  # the other hand (mirror image) looks the same after normalization
    assert np.allclose(normalize(M, 640, 480), normalize(P, 640, 480), atol=1e-6)
    for deg in (30, 45, -60):  # in-plane tilt is removed (rotate in pixel space, square image)
        t = np.radians(deg)
        T = P.copy()
        xy = P[:, :2] - P[0, :2]
        T[:, :2] = xy @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + P[0, :2]
        assert np.allclose(normalize(T, 500, 500), normalize(P, 500, 500), atol=1e-6)


def test_smoother_rejects_single_frame_glitch_and_follows_held_change():
    s = ChordSmoother(window=5, need=3)
    out = [s.update(x) for x in [1, 1, 1, 1, 4, 1, 1, 2, 2, 2, 2]]
    assert 4 not in out
    assert out[3] == 1
    assert out[-1] == 2


def test_smoother_goes_silent_after_hand_leaves():
    s = ChordSmoother(window=3, need=2, hold_no_hand=4)
    for _ in range(3):
        s.update(3)
    assert [s.update(None) for _ in range(4)] == [3, 3, 3, 0]


def test_saw_pitch():
    bank = SawBank(1)
    bank.set_notes([69])
    bank.freq[:] = 440.0
    y = bank.render(SR)[:, 0]
    wraps = np.sum((y[1:] - y[:-1]) < -1.0)
    assert abs(wraps - 440) <= 1


@pytest.mark.parametrize("mode", ["synth", "mix"])
def test_engine_modes_are_bounded_and_stop_on_silence(mode):
    rng = np.random.default_rng(0)
    eng = AudioEngine(mode=mode)
    mic = 0.3 * rng.standard_normal(2 * SR)
    out = eng.render_offline(mic, lambda t: 1 if t < 0.5 else 0)  # pad release is 0.9 s
    assert np.all(np.abs(out) <= 1.0)
    assert np.sqrt(np.mean(out[: SR // 2] ** 2)) > 0.01
    if mode == "synth":
        assert np.sqrt(np.mean(out[-SR // 4:] ** 2)) < 1e-3


def test_pad_starts_in_tune_from_silence():
    eng = AudioEngine(mode="synth")
    eng.render_offline(np.zeros(SR // 10), lambda t: 0)
    eng.set_chord(1)
    eng.process(np.zeros(BLOCK))
    np.testing.assert_allclose(eng.saw.freq, eng.saw.target)


def test_pad_is_warm():
    eng = AudioEngine(mode="synth")
    out = eng.render_offline(np.zeros(SR), lambda t: 1)[SR // 2:]
    spec = np.abs(np.fft.rfft(out)) ** 2
    f = np.fft.rfftfreq(len(out), 1 / SR)
    assert spec[f > 3000].sum() < 0.01 * spec.sum()


def test_chord_change_reaches_next_block():
    eng = AudioEngine(mode="synth")
    eng.set_chord(3)
    eng.process(np.zeros(eng.block))
    assert len(eng.change_latency_ms) == 1 and eng.change_latency_ms[0] < 50


def test_all_chords_defined():
    assert sorted(CHORDS) == [1, 2, 3, 4, 5]
