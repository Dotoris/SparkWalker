#!/usr/bin/env python3
"""Ablation figure in the same style as figures/samplers.png.

  python3 plot_ablation.py             writes figures/ablation.png

Geometric-mean speedup over FlexiWalker across the six datasets, one group of
bars per walker; each bar adds one optimization to the bar on its left. The
stages and their numbers come from plot_results.py (STAGES, ablation_data); a
stage that does not apply to a walker repeats the bar before it.
"""
import os

import plot_results as P
import plot_samplers_norm as N

FS = N.FS
W = N.W
FILLS = [colors for _, _, colors in N.METHODS]  # the samplers' four colors, same order
NAMES = {"Node2vec": ("Unweighted", "Node2Vec"), "Node2vec_weighted": ("Weighted", "Node2Vec"),
         "Metapath": ("Unweighted", "MetaPath"), "Metapath_weighted": ("Weighted", "MetaPath"),
         "PPR_second": ("Second-order", "PageRank")}
TICKS = [0, 0.5, 1, 1.5, 2, 2.5, 3]
X0, X1 = 92, 1142  # plot area
BH = 260
BW, GAP = 30, 4
LEG_ROW = FS * 1.45


def legend(cv, names, per_row=2):
    """Rows of `per_row` items, columns aligned, the block centered."""
    sw, pad, sep = FS * .8, FS * .35, FS * 1.8
    cols = [max(cv.width(n, FS) for n in names[c::per_row]) for c in range(per_row)]
    total = sum(sw + pad + c for c in cols) + sep * (per_row - 1)
    for k, (name, (fill, outline)) in enumerate(zip(names, FILLS)):
        c, r = k % per_row, k // per_row
        x = (W - total) / 2 + sum(sw + pad + cw + sep for cw in cols[:c])
        y = 8 + (r + .5) * LEG_ROW
        cv.rect(x, y - sw / 2, x + sw, y + sw / 2, fill, outline)
        cv.text(x + sw + pad, y, name, FS, "lm")


def main():
    data = P.ablation_data(P.load())
    names = [n for _, n in P.STAGES]
    leg_h = 8 + LEG_ROW * ((len(names) + 1) // 2) + 6
    top = leg_h + 14
    y0 = top + BH
    cv = N.Canvas(W, y0 + 5 + 2 * FS * 1.2 + 8)
    legend(cv, names)

    hi = TICKS[-1]
    ypos = lambda v: y0 - min(v, hi) / hi * BH
    for t in TICKS:
        if 0 < t < hi:
            cv.line(X0, ypos(t), X1, ypos(t), N.GRID)
        cv.text(X0 - 6, ypos(t), f"{t:g}", FS, "rm")
    cv.vtext(FS * .65, top + BH / 2, "Speedup", FS)

    gw = (X1 - X0) / len(P.WALKERS)
    span = len(P.STAGES) * BW + (len(P.STAGES) - 1) * GAP
    for i, w in enumerate(P.WALKERS):
        gx = X0 + i * gw + (gw - span) / 2
        for j, ((key, _), (fill, outline)) in enumerate(zip(P.STAGES, FILLS)):
            v = data[w][key]
            cv.rect(gx + j * (BW + GAP), ypos(v), gx + j * (BW + GAP) + BW, y0, fill, outline)
        for k, line in enumerate(NAMES.get(w, (w,))):
            cv.text(X0 + (i + .5) * gw, y0 + 5 + k * FS * 1.2, line, FS, "ma")
    cv.rect(X0, top, X1, y0, None, N.INK)

    path = os.path.join(P.HERE, "figures", "ablation.png")
    cv.im.save(path, dpi=(300, 300))
    print("wrote", path, cv.im.size)


if __name__ == "__main__":
    main()
