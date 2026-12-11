#!/usr/bin/env python3
"""Rejection sampling only: GPU-only speedup over CPU-only, geometric mean over
the six datasets, one bar per walker.

  python3 plot_rjs_gm.py               writes figures/rjs_gpu_cpu_gm.png

Same style and numbers as figures/samplers_gpu_cpu.png (the GM group, Rejection bar).
"""
import os

import plot_results as P
import plot_samplers_norm as N
import plot_samplers_speedup as X

FILL = dict((m, c) for m, _, c in N.METHODS)["rjs"][0]
W, H = 640, 330
X0, X1, TOP, BH = 92, 620, 22, 210
TICKS = [0, 2, 4, 6, 8]
BW = 44


def main():
    rows = [(label.split(" ", 1), r[("GM", "rjs")]) for label, _, r in X.ratios() if ("GM", "rjs") in r]
    if not rows:
        raise SystemExit("no results in results/samplers")
    top = max(TICKS[-1], max(v for _, v in rows) * 1.15)
    cv = N.Canvas(W, H)
    y0 = TOP + BH
    ypos = lambda v: y0 - v / top * BH
    for t in TICKS:
        if 0 < t:
            cv.line(X0, ypos(t), X1, ypos(t), N.GRID)
        cv.text(X0 - 7, ypos(t), f"{t:g}", 16, "rm")
    cv.vtext(X0 - 66, TOP + BH / 2, "Speedup (GPU/CPU)", 16)

    gw = (X1 - X0) / len(rows)
    for i, (words, v) in enumerate(rows):
        cx = X0 + (i + .5) * gw
        cv.rect(cx - BW / 2, ypos(v), cx + BW / 2, y0, FILL)
        cv.text(cx, ypos(v) - 4, f"{v:.1f}×", 15, "md")
        for k, line in enumerate(words):  # "Weighted" / "Node2Vec" on two lines
            cv.text(cx, y0 + 9 + k * 20, line, 15, "ma")
    cv.rect(X0, TOP, X1, y0, None, N.INK)
    cv.text((X0 + X1) / 2, y0 + 56, "Rejection sampling, geometric mean over six graphs", 16, "ma")

    path = os.path.join(P.HERE, "figures", "rjs_gpu_cpu_gm.png")
    cv.im.save(path, dpi=(300, 300))
    print("wrote", path, cv.im.size)
    for words, v in rows:
        print(f"  {' '.join(words):24s} {v:.2f}")


if __name__ == "__main__":
    main()
