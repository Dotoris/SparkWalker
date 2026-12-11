#!/usr/bin/env python3
"""Renders the performance figure as a PNG file with Pillow.

  figures/perf.png       throughput against FlexiWalker, per walker and dataset

(figures/ablation.png is drawn by plot_ablation.py.)

Same data and configuration choices as plot_results.py (which draws the page).
"""
import os

from PIL import Image, ImageDraw, ImageFont

import plot_results as P

S = 3  # pixels per layout unit (the layouts below are in 1/3-pixel units)
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
C = P.LIGHT


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, int(size * S))


class Canvas:
    def __init__(self, w, h):
        self.im = Image.new("RGB", (int(w * S), int(h * S)), C["surface"])
        self.d = ImageDraw.Draw(self.im)

    def line(self, x1, y1, x2, y2, color, width=1):
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=color, width=max(1, int(width * S / 2)))

    def bar(self, x, y0, w, h, color):
        if h <= 0:
            return
        r = min(3, w / 2, h) * S
        box = [x * S, (y0 - h) * S, (x + w) * S, y0 * S]
        if h * S < 2 * r + 2:  # too short to round
            self.d.rectangle(box, fill=color)
        else:
            self.d.rounded_rectangle(box, radius=r, fill=color, corners=(True, True, False, False))

    def text(self, x, y, s, size=11, color=None, anchor="la", bold=False):
        self.d.text((x * S, y * S), s, font=font(size, bold), fill=color or C["muted"], anchor=anchor)

    def swatch(self, x, y, color):
        self.d.rounded_rectangle([x * S, y * S, (x + 12) * S, (y + 12) * S], radius=3 * S, fill=color)

    def save(self, name):
        path = os.path.join(P.HERE, "figures", name)
        self.im.save(path, dpi=(300, 300))
        print("wrote", path, self.im.size)


def axis(cv, ticks, x0, x1, y0, scale, unit=""):
    for t in ticks:
        y = y0 - t * scale
        cv.line(x0, y, x1, y, C["grid"])
        cv.text(x0 - 6, y, P.fmt(t) + unit, anchor="rm")
    cv.line(x0, y0, x1, y0, C["base"])


def legend(cv, x, y, items, per_row=3, col_w=300):
    for k, (i, name) in enumerate(items):
        lx, ly = x + (k % per_row) * col_w, y + (k // per_row) * 20
        cv.swatch(lx, ly, C["s"][i])
        cv.text(lx + 19, ly + 6, name, size=12, color=C["text"], anchor="lm")


def perf(r):
    datasets = P.perf_datasets(r)
    wide = len(datasets) > 6
    cols, pw, ph, top = (2, 590, 280, 78) if wide else (3, 400, 280, 78)
    cv = Canvas(cols * pw + 20, top + (3 if wide else 2) * ph + 10)
    cv.text(20, 16, "Performance against FlexiWalker", size=17, color=C["text"], bold=True)
    cv.text(20, 40, "Million walk steps per second (higher is better); each panel has its own scale.",
            size=12)
    names = ["FlexiWalker (GPU)", "Ours, GPU", "Ours, GPU + CPU"]
    for k, w in enumerate(P.WALKERS):
        ox, oy = 10 + (k % cols) * pw, top + (k // cols) * ph
        W, H, L, R, T, B = pw, ph, 48, 14, 46, 32
        series = [(0, 0), (1, 1), (2, 2)]
        vals = {(c, d): P.perf_value(r, w, c, d) or 0 for c, _ in series for d in datasets}
        ticks = P.nice_ticks(max(vals.values()))
        y0, scale = oy + H - B, (H - B - T) / ticks[-1]
        cv.text(ox + L, oy + 8, w, size=13, color=C["text"], bold=True)
        cv.text(ox + L, oy + 26, "Ours: " + P.OURS_NOTE[w], size=10)
        axis(cv, ticks, ox + L, ox + W - R, y0, scale)
        gw = (W - L - R) / len(datasets)
        bw, gap = 14, 2
        for i, d in enumerate(datasets):
            gx = ox + L + i * gw + (gw - (3 * bw + 2 * gap)) / 2
            for j, (cfg, s) in enumerate(series):
                cv.bar(gx + j * (bw + gap), y0, bw, vals[(cfg, d)] * scale, C["s"][s])
            cv.text(ox + L + (i + .5) * gw, y0 + 7, P.SHORT[d], anchor="ma")
    # The sixth cell holds the legend.
    lx, ly = 10 + (len(P.WALKERS) % cols) * pw + 60, top + (len(P.WALKERS) // cols) * ph + 70
    for j, name in enumerate(names):
        cv.swatch(lx, ly + j * 26, C["s"][j])
        cv.text(lx + 20, ly + j * 26 + 6, name, size=13, color=C["text"], anchor="lm")
    cv.save("perf.png")


if __name__ == "__main__":
    results = P.load()
    os.makedirs(os.path.join(P.HERE, "figures"), exist_ok=True)
    perf(results)
