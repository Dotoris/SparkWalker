#!/usr/bin/env python3
"""The performance comparison of figures/perf.png per graph, drawn in the style
of figures/ablation.png and figures/samplers.png (same fonts, colors, frames).

  python3 plot_perf_gm.py      writes figures/perf_mid.png and figures/perf_large.png

One panel per walker, all five in one row; one group of bars per graph;
speedup over FlexiWalker. "Ours" is the final configuration, GPU + CPU.

perf_mid.png   the six mid-size graphs (results/summary.csv). "Ours" is the last
               stage of the ablation (plot_results.STAGE_SRC[w]["hybrid"]): lazy
               accept, constants and alias proposals on GPU + CPU, without the
               label index and the CPU hash table / fat edges. Graph in cudaMalloc
               memory for both.
perf_large.png uk-2005, twitter-2010 and sk-2005 (com-friendster is left out),
               both placements of the GPU's copy of the graph: the earlier
               cudaMalloc runs (run_large.sh, results/summary.csv) and the
               cudaMallocManaged runs (run_um.sh, results/um). Every bar is
               relative to FlexiWalker with cudaMallocManaged. For the Metapath
               walkers "Ours" comes from run_large_noidx.sh (results/large_noidx):
               the same runs without the label index, as in the ablation.
"""
import math
import os
import re

import plot_results as P
import plot_samplers_norm as N

FS = N.FS
# Panel k starts at LEFT + k * PITCH; its plot area follows a gutter as wide as
# its tick labels. PITCH is the narrowest that keeps the two-line captions
# ("(e) Second-order") apart.
LEFT, PITCH = 40, 240
BH = 210
LEG_ROW = FS * 1.45
LIGHT, BLUE, GREEN, YELLOW = ("#95BEE4", "#8EA9DB"), ("#5B9BD5", None), ("#70AD47", None), ("#FFC000", None)
CAPTIONS = {"Node2vec": ("Unweighted", "Node2Vec"), "Node2vec_weighted": ("Weighted", "Node2Vec"),
            "Metapath": ("Unweighted", "MetaPath"), "Metapath_weighted": ("Weighted", "MetaPath"),
            "PPR_second": ("Second-order", "PageRank")}
LARGE = ["uk-2005", "twitter-2010", "sk-2005"]
UM = os.path.join(P.HERE, "results", "um")
UM_LINE = re.compile(r"^(?:gpu|hybrid)\s+rep=0\s+time=\s*([\d.]+) ms\s+steps=(\d+)", re.M)


NOIDX = os.path.join(P.HERE, "results", "large_noidx")


def run_value(path):
    """Million steps per second of a single-rep run log, or None if it has no result."""
    if not os.path.exists(path):
        return None
    m = UM_LINE.search(open(path, errors="replace").read())
    return int(m.group(2)) / float(m.group(1)) / 1e3 if m else None


def um_value(d, w, cfg):
    return run_value(os.path.join(UM, f"{d}.{w}.{cfg}.txt"))


def ours_large(r, d, w):
    """Ours on a large graph, (cudaMalloc, cudaMallocManaged); no label index anywhere."""
    if w.startswith("Metapath"):
        return (run_value(os.path.join(NOIDX, f"{d}.{w}.malloc.txt")),
                run_value(os.path.join(NOIDX, f"{d}.{w}.um.txt")))
    return r.get((w, "hybrid ours", d)), um_value(d, w, "hybrid")


def ticks_for(hi):
    step = next(s for s in (0.25, 0.5, 1, 2, 5, 10, 20) if hi / s <= 4)
    return [k * step for k in range(int(math.ceil(hi / step - 1e-9)) + 1)]


def legend(cv, series, per_row, width):
    """Rows of `per_row` items, columns aligned, the block centered (as ablation.png)."""
    names = [n for n, _ in series]
    sw, pad, sep = FS * .8, FS * .35, FS * 1.8
    cols = [max(cv.width(n, FS) for n in names[c::per_row]) for c in range(per_row)]
    total = sum(sw + pad + c for c in cols) + sep * (per_row - 1)
    for k, (name, (fill, outline)) in enumerate(series):
        c, r = k % per_row, k // per_row
        x = (width - total) / 2 + sum(sw + pad + cw + sep for cw in cols[:c])
        y = 8 + (r + .5) * LEG_ROW
        cv.rect(x, y - sw / 2, x + sw, y + sw / 2, fill, outline)
        cv.text(x + sw + pad, y, name, FS, "lm")


def panel(cv, vals, ticks, datasets, series, x0, x1, top, caption, bw, lab):
    """vals: dataset -> one value per series (None: no result); lab: size of the graph names."""
    y0 = top + BH
    ypos = lambda v: y0 - v / ticks[-1] * BH
    for t in ticks:
        if 0 < t < ticks[-1]:
            cv.line(x0, ypos(t), x1, ypos(t), N.GRID)
        cv.text(x0 - 6, ypos(t), f"{t:g}", FS, "rm")
    gw = (x1 - x0) / len(datasets)
    gap = 3
    span = len(series) * bw + (len(series) - 1) * gap
    missing = False
    for i, d in enumerate(datasets):
        gx = x0 + i * gw + (gw - span) / 2
        for j, (v, (_, (fill, outline))) in enumerate(zip(vals[d], series)):
            bx = gx + j * (bw + gap)
            if v is None:
                cv.text(bx + bw / 2, y0 - 3, "OOM", FS * .55, "mb")
                missing = True
                continue
            h = max(y0 - ypos(v), .4)  # keep a hairline for the tiny bars
            cv.rect(bx, y0 - h, bx + bw, y0, fill, outline)
        cv.text(x0 + (i + .5) * gw, y0 + 5, P.SHORT[d], lab, "ma")
    cv.rect(x0, top, x1, y0, None, N.INK)
    for k, line in enumerate(caption):
        cv.text((x0 + x1) / 2, y0 + 9 + lab * 1.15 + k * FS * 1.2, line, FS, "ma")
    return missing


def figure(name, series, per_row, datasets, value, bw):
    vals = {w: {d: value(w, d) for d in datasets} for w in P.WALKERS}
    ticks = {w: ticks_for(max(v for row in vals[w].values() for v in row if v) * 1.05)
             for w in P.WALKERS}
    m = N.Canvas(1, 1)  # for measuring text
    gutter = max(m.width(f"{t:g}", FS) for tw in ticks.values() for t in tw) + 12
    pw = PITCH - gutter - 10
    # Graph names at the common size unless six of them do not fit under a panel.
    lab = FS * min(1.0, (pw / len(datasets) - 8) / max(m.width(P.SHORT[d], FS) for d in datasets))
    caps = [(f"({'abcde'[k]}) {CAPTIONS[w][0]}", CAPTIONS[w][1]) for k, w in enumerate(P.WALKERS)]
    last = LEFT + (len(P.WALKERS) - 1) * PITCH + gutter
    width = max(last + pw + 10, last + pw / 2 + max(m.width(c, FS) for c in caps[-1]) / 2 + 12)

    leg_h = 8 + LEG_ROW * ((len(series) + per_row - 1) // per_row) + 6
    top = leg_h + 14
    foot = top + BH + 9 + lab * 1.15 + 2 * FS * 1.2 + 6
    missing = any(v is None for row in vals.values() for vs in row.values() for v in vs)
    cv = N.Canvas(width, foot + (FS * 1.2 if missing else 0))
    legend(cv, series, per_row, width)
    cv.vtext(FS * .65, top + BH / 2, "Speedup", FS)
    for k, w in enumerate(P.WALKERS):
        x0 = LEFT + k * PITCH + gutter
        panel(cv, vals[w], ticks[w], datasets, series, x0, x0 + pw, top, caps[k], bw, lab)
    if missing:
        cv.text(LEFT + gutter, foot, "OOM: the run ran out of memory", FS * .8, "la")
    path = os.path.join(P.HERE, "figures", name)
    cv.im.save(path, dpi=(300, 300))
    print("wrote", path, cv.im.size)


def main():
    r = P.load()

    def mid(w, d):
        # The ablation's last stage: no label index, no CPU hash table or fat edges.
        base = r[(w, "GPU", d)]
        return [1.0, r[(w, P.STAGE_SRC[w]["hybrid"], d)] / base]

    figure("perf_mid.png", [("FlexiWalker", LIGHT), ("Ours", YELLOW)], 2,
           P.DATASETS, mid, 11)

    def large(w, d):
        base = um_value(d, w, "base")  # FlexiWalker, cudaMallocManaged
        vals = [r.get((w, "GPU", d)), base, *ours_large(r, d, w)]
        return [v / base if v else None for v in vals]

    figure("perf_large.png",
           [("FlexiWalker (cudaMalloc)", LIGHT), ("FlexiWalker (cudaMallocManaged)", BLUE),
            ("Ours (cudaMalloc)", GREEN), ("Ours (cudaMallocManaged)", YELLOW)], 2,
           LARGE, large, 11)


if __name__ == "__main__":
    main()
