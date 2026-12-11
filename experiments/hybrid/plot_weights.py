#!/usr/bin/env python3
"""Weighted Node2Vec under power-law, uniform and degree-based edge weights
(FlexiWalker Fig. 10 setup), in the style of figures/samplers.png.

  python3 plot_weights.py [walker]     writes figures/weights.png (one column)
                                       and figures/weights_wide.png (two columns, for slides)

One row per dataset; in it the weight distributions (alpha = 1.0 ... 4.0, then
uniform [1, 5) and degree-based) as groups of three bars: FlexiWalker (its
profiled per-vertex eRJS/eRVS choice), FlexiWalker forced to eRJS, and ours
(final version: lazy accept + alias proposals + hybrid execution, the
ablation's last stage and color). Bars are walk execution time on a log scale,
lower is better; each row has its own scale and y-axis title. A run stopped by run_weights.sh's
time limit (exit code 124 in its log) is marked T/O.
"""
import glob
import math
import os
import re
import sys

import plot_ablation as A
import plot_results as P
import plot_samplers_norm as N
import summarize_weights as SW

FS = N.FS
W = N.W
X0, X1 = 110, 1142  # plot area
BH = 190  # tall enough for the per-row y-axis title at FS
LEG_H = 8 + A.LEG_ROW + 6
ROW_H = BH + 100
BW, GAP = 30, 4
SERIES = [("flexi", "FlexiWalker", A.FILLS[0]), ("erjs", "FlexiWalker (eRJS)", A.FILLS[1]),
          ("hybrid", "Ours", A.FILLS[3])]
ORDER = ["a1.0", "a2.0", "a3.0", "a4.0", "uniform", "degree"]
LABELS = {"a1.0": "α=1.0", "a2.0": "α=2.0", "a3.0": "α=3.0", "a4.0": "α=4.0",
          "uniform": "Uniform", "degree": "Degree"}
NAMES = {"com-youtube": "com-youtube (YT)", "cit-Patents": "cit-Patents (CP)",
         "soc-LiveJournal1": "soc-LiveJournal1 (LJ)", "com-orkut": "com-orkut (OK)",
         "eu-2015-host": "eu-2015-host (EU)"}
CFG = {"flexi": "base", "erjs": "erjs", "hybrid": "als"}


def timeouts():
    """{(dataset, dist, stage)} of runs that hit the time limit."""
    out = set()
    for log in glob.glob(os.path.join(P.HERE, "results", "weights*.log")):
        for ds, dist, cfg in re.findall(r"^== (\S+) (\S+) (\S+) rc=124$", open(log).read(), re.M):
            out |= {(ds, dist, s) for s, c in CFG.items() if c == cfg}
    return out


def draw(t, datasets, dists, tout, cols, name):
    """cols panels per row; each column is W wide, laid out like the one-column figure."""
    rows = (len(datasets) + cols - 1) // cols
    width = W * cols if cols == 1 else 850 * cols
    colw = width / cols
    cv = N.Canvas(width, LEG_H + rows * ROW_H)
    sw, pad, sep = FS * .8, FS * .35, FS * 1.8
    x = (width - sum(sw + pad + cv.width(n, FS) for _, n, _ in SERIES) - sep * (len(SERIES) - 1)) / 2
    for _, name_, (fill, outline) in SERIES:
        y = 8 + A.LEG_ROW / 2
        cv.rect(x, y - sw / 2, x + sw, y + sw / 2, fill, outline)
        cv.text(x + sw + pad, y, name_, FS, "lm")
        x += sw + pad + cv.width(name_, FS) + sep
    first = LEG_H + 14

    for k, ds in enumerate(datasets):
        c, r = k % cols, k // cols
        x0, x1 = c * colw + X0, c * colw + colw - (W - X1)
        top = first + r * ROW_H
        y0 = top + BH
        cv.vtext(c * colw + FS * .65, top + BH / 2, "Exec. Time (s)", FS)
        vals = [v for kk, v in t.items() if kk[0] == ds]
        lo = 10 ** math.floor(math.log10(min(vals)))
        hi = 10 ** math.ceil(math.log10(max(vals)))
        ypos = lambda v: y0 - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * BH
        e = round(math.log10(lo))
        while 10 ** e <= hi * 1.001:
            y = ypos(10 ** e)
            if top < y < y0:
                cv.line(x0, y, x1, y, N.GRID)
            cv.text(x0 - 6, y, f"{10.0 ** e:g}", FS, "rm")
            e += 1
        gw = (x1 - x0) / len(dists)
        span = len(SERIES) * BW + (len(SERIES) - 1) * GAP
        for i, dist in enumerate(dists):
            gx = x0 + i * gw + (gw - span) / 2
            for j, (s, _, (fill, outline)) in enumerate(SERIES):
                bx = gx + j * (BW + GAP)
                v = t.get((ds, dist, s))
                if v:
                    cv.rect(bx, ypos(v), bx + BW, y0, fill, outline)
                elif (ds, dist, s) in tout:
                    cv.vtext(bx + BW / 2, y0 - BH * .22, "T/O", FS * .7)
            cv.text(x0 + (i + .5) * gw, y0 + 5, LABELS[dist], FS, "ma")
        cv.rect(x0, top, x1, y0, None, N.INK)
        cv.text((x0 + x1) / 2, y0 + 39, f"({'abcdefgh'[k]}) {NAMES.get(ds, ds)}", FS, "ma")

    path = os.path.join(P.HERE, "figures", name)
    cv.im.save(path, dpi=(300, 300))
    print("wrote", path, cv.im.size)


def main():
    walker = sys.argv[1] if len(sys.argv) > 1 else "Node2vec_weighted"
    ms, _, _ = SW.load(walker, what="ms")
    t = {k: v / 1000 for k, v in ms.items() if k[2] in CFG}  # seconds
    if not t:
        raise SystemExit("no results in results/weights")
    tout = timeouts()
    datasets = [d for d in SW.DATASETS if any(k[0] == d for k in t)]
    dists = [d for d in ORDER if any(k[1] == d for k in t)]
    draw(t, datasets, dists, tout, 1, "weights.png")
    draw(t, datasets, dists, tout, 2, "weights_wide.png")


if __name__ == "__main__":
    main()
