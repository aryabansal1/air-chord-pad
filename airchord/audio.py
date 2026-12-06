"""Audio engine: chord synth, chord mixed under the voice (baseline), and a channel vocoder.

`AudioEngine.process(mic_block)` is pure NumPy, so it runs offline (tests, rendering WAVs)
and inside the sounddevice callback for live use.
"""
import threading
import time

import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi, sosfilt, sosfilt_zi

SR = 48000
BLOCK = 256

# Voicings as MIDI notes: a bass note plus a close triad with smooth voice leading.
CHORDS = {
    1: [48, 60, 64, 67],  # C
    2: [50, 62, 65, 69],  # Dm
    3: [41, 60, 65, 69],  # F
    4: [43, 59, 62, 67],  # G
    5: [45, 60, 64, 69],  # Am
}
MODES = ("synth", "mix", "vocoder")


def midi_hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=np.float64) - 69) / 12)


class SawBank:
    """Band-limited (polyBLEP) sawtooth oscillators with continuous phase and pitch glide."""

    def __init__(self, n, sr=SR, glide_ms=15.0):
        self.sr = sr
        self.phase = np.random.default_rng(0).random(n)
        self.freq = np.full(n, 220.0)
        self.target = self.freq.copy()
        self.glide = np.exp(-1.0 / (sr * glide_ms / 1000.0))

    def set_notes(self, midi):
        self.target = midi_hz(midi)

    def render(self, n):
        k = np.arange(1, n + 1)[:, None]
        g = self.glide ** k
        f = self.target + (self.freq - self.target) * g  # (n, voices) exponential glide
        self.freq = f[-1].copy()
        dt = f / self.sr
        ph = (self.phase + np.cumsum(dt, axis=0)) % 1.0
        self.phase = ph[-1].copy()
        y = 2.0 * ph - 1.0
        # polyBLEP correction around the phase wrap.
        lo = ph < dt
        t = ph / dt
        y = np.where(lo, y - (t + t - t * t - 1.0), y)
        hi = ph > 1.0 - dt
        t = (ph - 1.0) / dt
        y = np.where(hi, y - (t * t + t + t + 1.0), y)
        return y


class Envelope:
    """Linear attack/release gate, per sample."""

    def __init__(self, sr=SR, attack_ms=8.0, release_ms=120.0):
        self.up = 1.0 / (sr * attack_ms / 1000.0)
        self.down = 1.0 / (sr * release_ms / 1000.0)
        self.level = 0.0

    def render(self, n, on):
        step = self.up if on else -self.down
        target = 1.0 if on else 0.0
        ramp = self.level + step * np.arange(1, n + 1)
        ramp = np.minimum(ramp, 1.0) if on else np.maximum(ramp, 0.0)
        self.level = float(ramp[-1]) if n else self.level
        if self.level == target:
            pass
        return ramp


class Vocoder:
    """Channel vocoder: the mic (modulator) band envelopes shape the chord (carrier) bands."""

    def __init__(self, sr=SR, n_bands=16, fmin=120.0, fmax=7000.0, env_ms=8.0):
        edges = np.geomspace(fmin, fmax, n_bands + 1)
        self.sos = [butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
                    for lo, hi in zip(edges[:-1], edges[1:])]
        # Modulator and carrier go through each band filter together as a 2-row array.
        self.z = [np.zeros((s.shape[0], 2, 2)) for s in self.sos]
        a = np.exp(-1.0 / (sr * env_ms / 1000.0))
        self.env_b, self.env_a = np.array([1 - a]), np.array([1.0, -a])
        self.ze = [lfilter_zi(self.env_b, self.env_a) * 0 for _ in self.sos]
        # Higher bands get a little more gain: speech energy falls off with frequency.
        self.tilt = np.geomspace(1.0, 4.0, n_bands)

    def process(self, mod, car):
        out = np.zeros_like(car)
        x = np.stack([mod, car])
        for i, s in enumerate(self.sos):
            (mb, cb), self.z[i] = sosfilt(s, x, axis=-1, zi=self.z[i])
            env, self.ze[i] = lfilter(self.env_b, self.env_a, np.abs(mb), zi=self.ze[i])
            out += cb * env * self.tilt[i]
        return out * 6.0


class AudioEngine:
    def __init__(self, sr=SR, block=BLOCK, mode="vocoder", synth_gain=0.12, voice_gain=0.8,
                 dry_in_vocoder=0.15, noise_gain=0.04):
        self.sr, self.block, self.mode = sr, block, mode
        self.synth_gain, self.voice_gain = synth_gain, voice_gain
        self.dry_in_vocoder, self.noise_gain = dry_in_vocoder, noise_gain
        self.saw = SawBank(4, sr)
        self.env = Envelope(sr)
        self.voc = Vocoder(sr)
        self.rng = np.random.default_rng(1)
        lp = min(5000.0, 0.45 * sr)
        self.pad_sos = butter(2, lp, fs=sr, output="sos")
        self.pad_z = sosfilt_zi(self.pad_sos) * 0
        self._chord = 0
        self._chord_time = None       # perf_counter when the current chord was requested
        self._lock = threading.Lock()
        self.change_latency_ms = []   # request -> first rendered block containing the chord
        self.recording = None
        self.cpu_ms = []

    # ---- control (called from the video thread) ----
    def set_chord(self, label):
        with self._lock:
            if label != self._chord:
                self._chord = label
                self._chord_time = time.perf_counter()

    def set_mode(self, mode):
        assert mode in MODES
        self.mode = mode

    # ---- signal path ----
    def _carrier(self, n, chord):
        if chord in CHORDS:
            self.saw.set_notes(CHORDS[chord])
        y = self.saw.render(n)
        amp = np.array([0.9, 0.6, 0.6, 0.6])
        return (y * amp).sum(axis=1) * self.env.render(n, chord in CHORDS)

    def process(self, mic):
        t0 = time.perf_counter()
        mic = np.asarray(mic, dtype=np.float64).reshape(-1)
        n = len(mic)
        with self._lock:
            chord, asked = self._chord, self._chord_time
            self._chord_time = None
        car = self._carrier(n, chord)
        if self.mode == "vocoder":
            car_n = car + self.noise_gain * self.rng.standard_normal(n) * self.env.level
            out = self.voc.process(mic, car_n) + self.dry_in_vocoder * mic
        else:
            pad, self.pad_z = sosfilt(self.pad_sos, car, zi=self.pad_z)
            out = self.synth_gain * pad
            if self.mode == "mix":
                out = out + self.voice_gain * mic
        out = np.tanh(out)  # soft clip
        if asked is not None:
            self.change_latency_ms.append((time.perf_counter() - asked) * 1000)
        self.cpu_ms.append((time.perf_counter() - t0) * 1000)
        if self.recording is not None:
            self.recording.append(out.astype(np.float32))
        return out.astype(np.float32)

    def render_offline(self, mic, chord_at):
        """Render a whole signal. `chord_at(t_seconds) -> label` drives chord changes."""
        out = []
        for i in range(0, len(mic), self.block):
            self.set_chord(chord_at(i / self.sr))
            out.append(self.process(mic[i:i + self.block]))
        return np.concatenate(out)

    # ---- live I/O ----
    def start(self, input_device=None, output_device=None):
        import sounddevice as sd

        def cb(indata, outdata, frames, tinfo, status):
            outdata[:, :] = self.process(indata[:, 0])[:, None]

        self.stream = sd.Stream(samplerate=self.sr, blocksize=self.block, channels=(1, 1),
                                dtype="float32", latency="low", callback=cb,
                                device=(input_device, output_device))
        self.stream.start()
        return self.stream.latency  # (input_s, output_s) as reported by PortAudio

    def stop(self):
        if getattr(self, "stream", None) is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
