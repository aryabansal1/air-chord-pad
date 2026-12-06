"""Build the Demo Day deck (.pptx, import into Google Slides) from the results/ files.

Usage: python scripts/make_slides.py [--latency results/latency_darwin_live.json]
Speaker notes on each slide carry the script and who says it.
"""
import argparse
import glob
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
NAVY, BLUE, GREY, WHITE = (RGBColor(0x1F, 0x3B, 0x73), RGBColor(0x4A, 0x6F, 0xA5),
                           RGBColor(0x55, 0x55, 0x55), RGBColor(0xFF, 0xFF, 0xFF))
ACCENT = RGBColor(0xE0, 0x7A, 0x1F)


def load(name, default=None):
    p = R / name
    return json.load(open(p)) if p.exists() else default


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(13.333), Inches(7.5)
        self.blank = self.p.slide_layouts[6]

    def slide(self, title, notes="", hidden=False):
        s = self.p.slides.add_slide(self.blank)
        bar = s.shapes.add_shape(1, 0, 0, self.p.slide_width, Inches(1.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        self.text(s, title, 0.5, 0.18, 12.3, 0.8, 30, WHITE, bold=True)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        if hidden:
            s._element.set("show", "0")
        return s

    def text(self, s, txt, x, y, w, h, size=20, color=GREY, bold=False, align=None):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, line in enumerate(txt.split("\n") if isinstance(txt, str) else txt):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = line
            para.font.size, para.font.color.rgb, para.font.bold = Pt(size), color, bold
            para.space_after = Pt(size * 0.45)
            if align:
                para.alignment = align
        return tb

    def bullets(self, s, items, x=0.6, y=1.4, w=12, h=5.5, size=22):
        return self.text(s, ["•  " + i for i in items], x, y, w, h, size)

    def image(self, s, path, x, y, w=None, h=None):
        if Path(path).exists():
            s.shapes.add_picture(str(path), Inches(x), Inches(y),
                                 Inches(w) if w else None, Inches(h) if h else None)
        else:
            self.text(s, f"[missing {Path(path).name}]", x, y, 5, 1, 16, ACCENT)

    def table(self, s, rows, x, y, w, col_w=None, size=16, highlight=None):
        t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                               Inches(0.45 * len(rows))).table
        for j, cw in enumerate(col_w or []):
            t.columns[j].width = Inches(cw)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.text = str(v)
                para = c.text_frame.paragraphs[0]
                para.font.size = Pt(size)
                para.font.bold = i == 0 or i == highlight
                para.font.color.rgb = WHITE if i == 0 else (NAVY if i == highlight else GREY)
                c.fill.solid()
                c.fill.fore_color.rgb = NAVY if i == 0 else (
                    RGBColor(0xFF, 0xF1, 0xE0) if i == highlight else RGBColor(0xF4, 0xF6, 0xFA))
        return t


def pct(x):
    return "–" if x is None else f"{x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", default=None, help="latency json (default: newest live, else offline)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "AirChordPad_DemoDay.pptx"))
    a = ap.parse_args()
    hag = load("hagrid_eval.json", {})
    ph = load("photos_iteration5.json", {})
    sm = load("smoothing_eval.json", [])
    lat_files = sorted(glob.glob(str(R / "latency_*live*.json"))) or sorted(glob.glob(str(R / "latency_*.json")))
    lat = json.load(open(a.latency or lat_files[-1])) if (a.latency or lat_files) else {}

    d = Deck()

    # 1 title
    s = d.p.slides.add_slide(d.blank)
    bg = s.shapes.add_shape(1, 0, 0, d.p.slide_width, d.p.slide_height)
    bg.fill.solid(), bg.line.fill.background()
    bg.fill.fore_color.rgb = NAVY
    d.text(s, "Air Chord Pad", 0.8, 2.0, 11.5, 1.4, 60, WHITE, bold=True)
    d.text(s, "A webcam instrument where your fingers pick the chord\nand your voice becomes the harmony",
           0.8, 3.4, 11.5, 1.4, 26, WHITE)
    d.text(s, "Meha Gaba & Arya Bansal  ·  Group 52  ·  CIS 5810 Demo Day", 0.8, 5.6, 11.5, 0.6, 18, WHITE)
    s.notes_slide.notes_text_frame.text = (
        "ARYA (15 s): Hi, we're Meha and Arya. Air Chord Pad lets anyone play chords with one hand "
        "in front of a laptop camera, and turns their singing voice into that chord.")

    # 2 problem
    s = d.slide("Goal: live harmony without learning an instrument",
                "ARYA (30 s): Singers who don't play keys or guitar can't accompany themselves. "
                "We wanted the simplest possible controller: hold up 0 to 5 fingers. Two hard "
                "requirements: the right chord, and fast enough to play in time.")
    d.bullets(s, ["Audience: singers and non-instrumentalists who want chords behind their voice",
                  "Controller: one hand, any webcam. Fingers 0–5 → silence, C, Dm, F, G, Am",
                  "Requirement 1: right chord, even with a tilted or rotated hand",
                  "Requirement 2: stable and fast. No flicker, chord on the beat (target ≤ 150 ms, a 16th note at 100 bpm)"],
              size=24)
    d.table(s, [["fingers", "0", "1", "2", "3", "4", "5"],
                ["chord", "silence", "C", "Dm", "F", "G", "Am"]], 1.5, 5.2, 10.3, size=20)

    # 3 pipeline
    s = d.slide("Pipeline",
                "MEHA (40 s): Each webcam frame goes to MediaPipe, which gives 21 3D hand landmarks. "
                "We normalize them so position, size and in-plane rotation don't matter, and add "
                "finger bend angles and fingertip distances: 78 numbers. A small neural network "
                "trained on HaGRID picks the class, a 3-of-5 vote stops flicker, and the audio engine "
                "plays the chord. In vocoder mode the microphone shapes the chord.")
    d.image(s, R / "pipeline.png", 0.4, 1.6, w=12.5)
    d.bullets(s, ["Features (78): wrist-centred, scale- and rotation-normalized landmarks + 5 bend angles + 10 fingertip distances",
                  "Everything runs on a laptop CPU in Python: OpenCV, MediaPipe, NumPy/SciPy, sounddevice"],
              y=4.6, size=19)

    # 4 iterations
    rows = [["Iteration", "Method", "All 36 photos", "18 tilted photos"],
            ["1  baseline", "2D finger-count rule", "58.3%", "22.2%"],
            ["2", "detection retry", "58.3%", "22.2%"],
            ["3", "3D bend-angle rule", "41.7%", "22.2%"],
            ["4", "logistic regression (our 36 photos)", "22.2%", "5.6%"]]
    mlp = ph.get("it5", {})
    rows.append(["5  new", f"MLP trained on HaGRIDv2 ({hag.get('n_train', 0) / 1000:.1f}k hands)", pct(mlp.get("all")),
                 pct(mlp.get("tilted"))])
    s = d.slide("Recognition: from rules to a HaGRID-trained model",
                "MEHA (45 s): At the midterm, the simple finger-count rule was best at 58 percent, "
                "but only 22 percent on tilted hands, and a classifier trained on our own 36 photos "
                "overfit badly. So we trained on HaGRIDv2, a public dataset of thousands of people: "
                "we ran MediaPipe on its images and trained an MLP. Iteration 5 is the new row.")
    d.table(s, rows, 0.8, 1.5, 11.7, col_w=[2.0, 5.1, 2.3, 2.3], size=18, highlight=5)
    te = hag.get("accuracy", {})
    d.text(s, f"HaGRID test split ({hag.get('n_test', 0):,} hands, people never seen in training): "
              f"MLP {pct(te.get('MLP 128-64'))}, logistic regression "
              f"{pct(te.get('logistic regression'))}, midterm rule {pct(te.get('baseline rule'))}",
           0.8, 4.9, 11.7, 0.8, 19, NAVY, bold=True)
    d.text(s, "Same 36 photos and the same MediaPipe detections as the midterm, so rows are directly comparable.",
           0.8, 5.7, 11.7, 0.6, 16)

    # 5 photo examples
    s = d.slide("Iteration 5 on our photos",
                "MEHA (20 s): Here are our photos with the new predictions. Green is correct. "
                "Mention the remaining confusion from the matrix in the backup slide.")
    d.image(s, R / "photos_iteration5.png", 0.3, 1.6, w=12.7)
    d.bullets(s, [f"Flat hands: {pct(ph.get('it5', {}).get('flat'))} (rule {pct(ph.get('base', {}).get('flat'))})",
                  f"Tilted hands: {pct(ph.get('it5', {}).get('tilted'))} (rule {pct(ph.get('base', {}).get('tilted'))})",
                  "Remaining errors: tilted 2 and 5 read as 3 (fingers overlap when the hand turns sideways)"],
              y=4.3, size=20)

    # 6 smoothing
    base = next((r for r in sm if r["window"] == 1), None)
    pick = next((r for r in sm if r["window"] == 5 and r["need"] == 3), None)
    cut = (1 - pick["flicker_per_min"] / base["flicker_per_min"]) * 100 if base and pick else 0
    s = d.slide(f"Temporal smoothing: {cut:.0f}% less flicker for {pick['delay_ms'] if pick else 0:.0f} ms",
                "ARYA (30 s): Frame-by-frame predictions flicker when the hand is between shapes. "
                "We keep the last 5 predictions and switch only when 3 agree. In simulation with "
                "our classifier's error rate this cuts false chord changes by about 80 percent and adds "
                "about 70 ms, roughly 2 frames.")
    d.image(s, R / "smoothing_tradeoff.png", 0.4, 1.3, h=5.0)
    if sm:
        trows = [["Window", "Votes", "Extra changes / min", "Delay"]]
        for r in sm:
            trows.append([r["window"], r["need"], f"{r['flicker_per_min']:.1f}", f"{r['delay_ms']:.0f} ms"])
        hi = next((i + 1 for i, r in enumerate(sm) if r["window"] == 5 and r["need"] == 3), None)
        d.table(s, trows, 7.6, 1.4, 5.3, size=14, highlight=hi)

    # 7 audio
    s = d.slide("Audio: synth, mic + chord, and a 16-band vocoder",
                "ARYA (35 s): Three modes. The baseline mixes a synth chord under the mic. The "
                "vocoder splits the voice into 16 frequency bands and uses each band's loudness to "
                "shape a sawtooth chord, so the chord takes on your words and rhythm. You can see the "
                "voice's rhythm imposed on the chord's harmonics at the bottom.")
    d.image(s, R / "audio_modes.png", 0.3, 1.2, h=6.1)
    d.bullets(s, ["synth: 4-voice saw pad, 10 ms attack",
                  "mix (baseline): mic + pad",
                  "vocoder: 16 bands, 120 Hz–7 kHz, 8 ms envelopes",
                  "48 kHz, 256-sample blocks (5.3 ms)"], x=9.2, y=1.6, w=4.0, size=17)

    # 8 latency
    s = d.slide("Latency", "MEHA (30 s): We timed every stage on our laptop. Read out the hand-to-sound "
                "total and the voice path, and that MediaPipe dominates.")
    if lat:
        bm = lat.get("audio_block_ms", 5.3)
        lrows = [["Stage", "Time"],
                 ["Camera frame wait (30 fps, worst case)", f"{lat.get('camera_frame_ms', 33.3):.1f} ms"],
                 ["MediaPipe tracking (median / p95)", f"{lat['track_ms_median']:.1f} / {lat['track_ms_p95']:.1f} ms"],
                 ["Classifier + smoothing", f"{lat['classify_ms_median']:.2f} ms"],
                 ["Smoothing wait (3 of 5 votes)", f"{lat.get('smoothing_delay_ms', 0):.0f} ms"],
                 ["Audio block", f"{bm:.1f} ms"]]
        for m, v in lat.get("audio_cpu_ms", {}).items():
            lrows.append([f"Audio compute per block, {m}", f"{v:.2f} ms"])
        if lat.get("device_latency_ms"):
            dv = lat["device_latency_ms"]
            lrows.append(["Sound card in / out buffers", f"{dv['input']:.1f} / {dv['output']:.1f} ms"])
        lrows.append(["Chord change, hand → sound (estimate)", f"{lat.get('chord_path_ms', 0):.0f} ms"])
        d.table(s, lrows, 0.8, 1.4, 11.7, col_w=[8.2, 3.5], size=17, highlight=len(lrows) - 1)
        d.text(s, f"Measured on: {lat.get('machine', '?')}", 0.8, 6.8, 11.7, 0.5, 14)

    # 9 demo
    s = d.slide("Demo", "BOTH: play the video (or go live). Arya performs, Meha narrates the chord names "
                "and what to listen for: smoothing on/off, then vocoder.")
    d.text(s, "[ Insert → Video → demo video from Google Drive ]", 2.5, 3.2, 8.3, 1, 28, ACCENT,
           align=PP_ALIGN.CENTER)

    # 10 limits
    s = d.slide("What we learned and what's next",
                "ARYA (25 s): Big lessons: training data from many people beat hand-tuned rules and "
                "beat training on our own 36 photos; smoothing is nearly free. Next: more chords via "
                "two hands, and pitch tracking so the chord follows the key you sing in. Thank you, questions?")
    d.bullets(s, ["Data beats rules: HaGRID's thousands of people fixed tilted hands that our rule missed",
                  "Training on 36 photos of 2 people overfit (iteration 4); public data generalizes",
                  f"A 3-of-5 vote cuts false chord changes by {cut:.0f}% for {pick['delay_ms'] if pick else 0:.0f} ms of delay",
                  "Limits: one hand, 5 chords, needs decent light; thumb is the least reliable finger",
                  "Next: second hand for chord quality / key, pitch tracking to auto-pick the key, MIDI out"],
              size=22)

    # backups (hidden)
    s = d.slide("Backup: confusion matrices", "Use for questions about which gestures fail.", hidden=True)
    cm = hag.get("confusion")
    if cm:
        d.text(s, "HaGRID test, MLP (rows true, cols predicted)", 0.6, 1.3, 6, 0.5, 16, NAVY, bold=True)
        d.table(s, [[""] + [str(i) for i in range(6)]] + [[str(i)] + r for i, r in enumerate(cm)],
                0.6, 1.8, 6.0, size=14)
    pc = ph.get("it5_confusion")
    if pc:
        d.text(s, "Our 36 photos, MLP (- = no hand)", 7.0, 1.3, 6, 0.5, 16, NAVY, bold=True)
        d.table(s, [[""] + [str(i) for i in range(6)] + ["-"]] + [[str(i)] + r for i, r in enumerate(pc)],
                7.0, 1.8, 5.8, size=14)

    s = d.slide("Backup: data and training details", "", hidden=True)
    d.bullets(s, [f"HaGRIDv2 512px mirror; MediaPipe re-run on {hag.get('n_train', '?')} train / "
                  f"{hag.get('n_test', '?')} test hands",
                  "Gestures: fist→0, one→1, peace/two_up→2, three/three2/three3→3, four→4, palm/stop→5",
                  "Classes balanced; 2× landmark jitter augmentation",
                  "MLP 78→128→64→6, ReLU, Adam, early stopping; inference is 3 NumPy matmuls (~0.1 ms)",
                  "HaGRID train/test split is by person, so test accuracy = unseen users"], size=20)

    s = d.slide("Backup: how the vocoder works", "", hidden=True)
    d.bullets(s, ["Carrier: the chord as band-limited sawtooth voices + a little noise (for consonants)",
                  "Modulator: the microphone",
                  "16 log-spaced band-pass pairs, 120 Hz – 7 kHz (4th-order Butterworth)",
                  "Per band: rectify the voice band, low-pass at ~125 Hz → envelope, multiply the chord band",
                  "Sum bands + 15% dry voice; runs block by block with saved filter state"], size=20)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    d.p.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
