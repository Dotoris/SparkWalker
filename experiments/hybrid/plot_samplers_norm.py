#!/usr/bin/env python3
"""Draws the sampler comparison in the style of FlexiWalker's Fig. 3 (figures/sample.png).

  python3 plot_samplers_norm.py        writes figures/samplers.png

One row per walker, GPU-only panel on the left and CPU-only panel on the right.
Each bar is a method's execution time normalized to inverse transform sampling
on the same device (ITS = 1, lower is better). Every method runs the same walks,
so time per step is 1 / throughput and the ratio is ITS throughput divided by the
method's throughput. Like the paper, the axis stops at 1.2 and taller bars are cut
at the top edge.
"""
import os

from PIL import Image, ImageDraw, ImageFont

import plot_results as P
import summarize_samplers as S

K = 2.5  # pixels per layout unit
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

WALKERS = [
    ("Node2vec", "Unweighted Node2Vec"),
    ("Node2vec_weighted", "Weighted Node2Vec"),
    ("Metapath", "Unweighted MetaPath"),
    ("Metapath_weighted", "Weighted MetaPath"),
    ("PPR_second", "Second-order PageRank"),
]
DEVICES = [("gpu", "GPU only"), ("cpu", "CPU only")]
# Same order and colors as the reference figure; (fill, outline).
METHODS = [
    ("its", "Inverse Transform", ("#95BEE4", "#8EA9DB")),
    ("als", "Alias", ("#5B9BD5", None)),
    ("rvs", "Reservoir", ("#70AD47", None)),
    ("rjs", "Rejection", ("#FFC000", None)),
]
TOP, TICKS = 1.2, [0, 0.4, 0.8, 1.2]
GRID, INK = "#CCD4DE", "#000000"

# Short rows and text as large as the panel width allows: at FS the longest
# caption, "(j) Second-order PageRank, CPU only", is about 480 of the 496 units.
FS = 26                            # every label
W = 1150
BOXES = [(86, 582), (646, 1142)]   # plot area x range of the left and right panel
BH = 130                           # plot area height
LEGEND_H, ROW_H = 44, 222
BW, GAP = 12, 3                    # bar width, gap between bars of a group


def font(size):
    return ImageFont.truetype(FONT, int(size * K))


class Canvas:
    def __init__(self, w, h):
        self.im = Image.new("RGB", (int(w * K), int(h * K)), "white")
        self.d = ImageDraw.Draw(self.im)

    def line(self, x1, y1, x2, y2, color, width=1):
        self.d.line([x1 * K, y1 * K, x2 * K, y2 * K], fill=color, width=max(1, round(width * K * .8)))

    def rect(self, x0, y0, x1, y1, fill, outline=None):
        self.d.rectangle([x0 * K, y0 * K, x1 * K, y1 * K], fill=fill, outline=outline,
                         width=max(1, round(K * .4)) if outline else 0)

    def text(self, x, y, s, size, anchor="la"):
        self.d.text((x * K, y * K), s, font=font(size), fill=INK, anchor=anchor)

    def vtext(self, x, y, s, size):
        """Text rotated 90 degrees counter-clockwise, centered on (x, y)."""
        f = font(size)
        l, t, r, b = f.getbbox(s)
        tile = Image.new("L", (r - l + 4, b - t + 4), 0)
        ImageDraw.Draw(tile).text((2 - l, 2 - t), s, font=f, fill=255)
        tile = tile.rotate(90, expand=True)
        ink = Image.new("RGB", tile.size, INK)
        self.im.paste(ink, (int(x * K - tile.width / 2), int(y * K - tile.height / 2)), tile)

    def width(self, s, size):
        return font(size).getlength(s) / K


def panel(cv, best, datasets, dev, x0, x1, top, caption):
    y0 = top + BH
    ypos = lambda v: y0 - min(v, TOP) / TOP * BH
    for t in TICKS:
        if 0 < t < TOP:
            cv.line(x0, ypos(t), x1, ypos(t), GRID)
        cv.text(x0 - 6, ypos(t), f"{t:g}", FS, "rm")

    gw = (x1 - x0) / len(datasets)
    span = len(METHODS) * BW + (len(METHODS) - 1) * GAP
    for i, ds in enumerate(datasets):
        base = best.get((ds, f"{dev}-its"))
        gx = x0 + i * gw + (gw - span) / 2
        for j, (m, _, (fill, outline)) in enumerate(METHODS):
            v = best.get((ds, f"{dev}-{m}"))
            if base and v:
                h = max(y0 - ypos(base / v), .4)  # keep a hairline for the tiny bars
                bx = gx + j * (BW + GAP)
                cv.rect(bx, y0 - h, bx + BW, y0, fill, outline)
        cv.text(x0 + (i + .5) * gw, y0 + 5, P.SHORT.get(ds, ds).rstrip("*"), FS, "ma")
    cv.rect(x0, top, x1, y0, None, INK)  # plot area border, drawn over the clipped bars
    cv.text((x0 + x1) / 2, y0 + 39, caption, FS, "ma")


def legend(cv, width, height, size):
    items = [(name, colors) for _, name, colors in METHODS]
    sw, pad, sep = size * .8, size * .35, size * 1.8
    total = sum(sw + pad + cv.width(n, size) for n, _ in items) + sep * (len(items) - 1)
    x, y = (width - total) / 2, height / 2
    for name, (fill, outline) in items:
        cv.rect(x, y - sw / 2, x + sw, y + sw / 2, fill, outline)
        cv.text(x + sw + pad, y, name, size, "lm")
        x += sw + pad + cv.width(name, size) + sep


def main():
    rows = []
    for w, label in WALKERS:
        best, _, _, _, datasets = S.load(os.path.join(P.HERE, "results", "samplers"), w)
        if best:
            rows.append((label, best, datasets))
    if not rows:
        raise SystemExit("no results in results/samplers")

    cv = Canvas(W, LEGEND_H + len(rows) * ROW_H)
    legend(cv, W, LEGEND_H, FS)
    # One y-axis title for the whole figure: a per-row one does not fit the short rows.
    first, last = LEGEND_H + 14, LEGEND_H + 14 + (len(rows) - 1) * ROW_H + BH
    cv.vtext(FS * .65, (first + last) / 2, "Normalized Execution Time", FS)
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    for r, (label, best, datasets) in enumerate(rows):
        top = LEGEND_H + 14 + r * ROW_H
        for (dev, dev_name), (x0, x1) in zip(DEVICES, BOXES):
            panel(cv, best, datasets, dev, x0, x1, top, f"({next(letters)}) {label}, {dev_name}")

    path = os.path.join(P.HERE, "figures", "samplers.png")
    cv.im.save(path, dpi=(300, 300))
    print("wrote", path, cv.im.size)


if __name__ == "__main__":
    main()
