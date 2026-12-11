#!/usr/bin/env python3
"""GPU-only throughput divided by CPU-only throughput, per sampling method.

  python3 plot_samplers_speedup.py     writes figures/samplers_gpu_cpu.png

Same style as figures/samplers.png (plot_samplers_norm.py): one panel per walker,
the six datasets plus their geometric mean (GM), one bar per method. The axis is
log2 and the bars start at 1 (equal speed), so a bar going down means the CPU
was faster. Every panel shares the same scale.
"""
import math
import os

import plot_results as P
import plot_samplers_norm as N
import summarize_samplers as S

W = 1150
BOXES = [(92, 572), (648, 1128)]  # plot area x range of the left and right panel
LEGEND_H = 46
BH = 220
ROW_H = 320
BOX_W = BOXES[0][1] - BOXES[0][0]


def ratios():
    """[(label, datasets, {(ds, method): gpu/cpu})] for the walkers with results."""
    out = []
    for w, label in N.WALKERS:
        best, _, _, _, datasets = S.load(os.path.join(P.HERE, "results", "samplers"), w)
        r = {(ds, m): best[(ds, f"gpu-{m}")] / best[(ds, f"cpu-{m}")]
             for ds in datasets for m, _, _ in N.METHODS
             if best.get((ds, f"gpu-{m}")) and best.get((ds, f"cpu-{m}"))}
        if r:
            for m, _, _ in N.METHODS:
                vals = [r[(ds, m)] for ds in datasets if (ds, m) in r]
                if vals:
                    r[("GM", m)] = math.exp(sum(map(math.log, vals)) / len(vals))
            out.append((label, datasets + ["GM"], r))
    return out


def panel(cv, r, groups, x0, x1, top, caption, lo, hi, ytitle):
    y0 = top + BH
    ypos = lambda v: y0 - (math.log2(v) - math.log2(lo)) / (math.log2(hi) - math.log2(lo)) * BH
    t = lo
    while t <= hi * 1.001:
        if lo < t < hi:
            cv.line(x0, ypos(t), x1, ypos(t), N.GRID)
        cv.text(x0 - 7, ypos(t), f"{t:g}", 16, "rm")
        t *= 2
    if ytitle:
        cv.vtext(x0 - 66, top + BH / 2, "Speedup (GPU/CPU)", 16)

    gw = (x1 - x0) / len(groups)
    bw, gap = 10, 3
    span = len(N.METHODS) * bw + (len(N.METHODS) - 1) * gap
    one = ypos(1)
    for i, g in enumerate(groups):
        gx = x0 + i * gw + (gw - span) / 2
        for j, (m, _, (fill, outline)) in enumerate(N.METHODS):
            v = r.get((g, m))
            if v:
                bx = gx + j * (bw + gap)
                a, b = sorted((one, ypos(v)))
                cv.rect(bx, a, bx + bw, max(b, a + .4), fill, outline)
        cv.text(x0 + (i + .5) * gw, y0 + 10, P.SHORT.get(g, g).rstrip("*"), 16, "ma")
    cv.line(x0, one, x1, one, N.INK)  # equal speed
    cv.rect(x0, top, x1, y0, None, N.INK)
    cv.text((x0 + x1) / 2, y0 + 37, caption, 17, "ma")


def main():
    rows = ratios()
    if not rows:
        raise SystemExit("no results in results/samplers")
    vals = [v for _, _, r in rows for v in r.values()]
    lo = min(0.5, 2 ** math.floor(math.log2(min(vals))))
    hi = max(2, 2 ** math.ceil(math.log2(max(vals))))

    n_rows = (len(rows) + 1) // 2
    cv = N.Canvas(W, LEGEND_H + n_rows * ROW_H)
    N.legend(cv, W, LEGEND_H, 16)
    for k, (label, groups, r) in enumerate(rows):
        x0, x1 = BOXES[k % 2]
        ytitle = k % 2 == 0
        if k == len(rows) - 1 and k % 2 == 0:  # last panel alone in its row: center it
            x0 = (W - BOX_W) / 2 + 30
            x1 = x0 + BOX_W
        top = LEGEND_H + 14 + (k // 2) * ROW_H
        panel(cv, r, groups, x0, x1, top, f"({'abcdefghij'[k]}) {label}", lo, hi, ytitle)

    path = os.path.join(P.HERE, "figures", "samplers_gpu_cpu.png")
    cv.im.save(path, dpi=(300, 300))
    print("wrote", path, cv.im.size)


if __name__ == "__main__":
    main()
