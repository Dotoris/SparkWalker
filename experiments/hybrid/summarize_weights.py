#!/usr/bin/env python3
"""Tabulates results/weights/ (run_weights.sh): weighted walks under uniform,
power-law (Pareto alpha) and degree-based edge weights, FlexiWalker vs ours.

  python3 summarize_weights.py [walker]

load() returns {(dataset, dist, stage): median Msteps/s} with the stages of
plot_results.STAGES plus erjs: flexi (FlexiWalker GPU), erjs (the same kernel
forced to rejection sampling), lazy (ours GPU, lazy accept),
alias (ours GPU, + alias proposals), hybrid (ours GPU + CPU, + alias).
"""
import glob
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# eu-2015-host results exist for FlexiWalker and ours but are left out: eRJS alone
# did not finish there (see run_weights.sh).
DATASETS = ["com-youtube", "cit-Patents", "soc-LiveJournal1", "com-orkut"]
DISTS = ["uniform", "a1.0", "a2.0", "a3.0", "a4.0", "degree"]
SRC = {"flexi": ("base", "gpu"), "erjs": ("erjs", "gpu"), "lazy": ("opt", "gpu"),
       "alias": ("als", "gpu"), "hybrid": ("als", "hybrid")}
LINE = re.compile(r"^(gpu|cpu|hybrid|auto)\s+rep=\d+\s+time=\s*([\d.]+) ms.*?([\d.]+) Msteps/s", re.M)
STATS = re.compile(r"^\[stats (\w+)\s*\].*?P\(return\)=([\d.]+)\s+P\(common-neighbor\)=([\d.]+)", re.M)


def load(walker="Node2vec_weighted", what="msteps"):
    """what="msteps" (median M steps/s) or "ms" (median walk time in ms)."""
    runs, stats, fail = {}, {}, {}
    for path in glob.glob(os.path.join(HERE, "results", "weights", f"*.{walker}.*.txt")):
        ds, dist, _, cfg = _split(path, walker)
        txt = open(path).read()
        by_mode = {}
        for m in LINE.finditer(txt):
            by_mode.setdefault(m.group(1), []).append(float(m.group(3 if what == "msteps" else 2)))
        for mode, v in by_mode.items():
            runs[(ds, dist, cfg, mode)] = statistics.median(v)
        for m in STATS.finditer(txt):
            stats[(ds, dist, cfg, m.group(1))] = (float(m.group(2)), float(m.group(3)))
        if not by_mode:
            fail[(ds, dist, cfg)] = "no result (timeout or error)"
    out = {}
    for (ds, dist, cfg, mode), v in runs.items():
        for stage, (c, m) in SRC.items():
            if (c, m) == (cfg, mode):
                out[(ds, dist, stage)] = v
    return out, stats, fail


def _split(path, walker):
    """<ds>.<dist>.<walker>.<cfg>.txt, where dist may contain a dot (a1.0)."""
    name = os.path.basename(path)[:-4]
    head, cfg = name.rsplit(f".{walker}.", 1)
    ds, dist = head.split(".", 1)
    return ds, dist, walker, cfg


def gmean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def main():
    walker = sys.argv[1] if len(sys.argv) > 1 else "Node2vec_weighted"
    r, stats, fail = load(walker)
    stages = list(SRC)
    print(f"{walker}: median M steps/s, and speedup over FlexiWalker (x)")
    print(f"{'dataset':18s} {'weights':8s}" + "".join(f"{s:>9s}" for s in stages) +
          "".join(f"{s + ' x':>9s}" for s in stages[1:]))
    for dist in DISTS:
        for ds in DATASETS:
            if (ds, dist, "flexi") not in r and not any(k[:2] == (ds, dist) for k in fail):
                continue
            v = [r.get((ds, dist, s)) for s in stages]
            line = f"{ds:18s} {dist:8s}" + "".join(f"{x:9.1f}" if x else f"{'-':>9s}" for x in v)
            line += "".join(f"{x / v[0]:9.2f}" if x and v[0] else f"{'-':>9s}" for x in v[1:])
            print(line)
        sp = {s: [r[(ds, dist, s)] / r[(ds, dist, "flexi")] for ds in DATASETS
                  if (ds, dist, s) in r and (ds, dist, "flexi") in r] for s in stages[1:]}
        if any(sp.values()):
            print(f"{'  gmean':18s} {dist:8s}" + " " * 36 +
                  "".join(f"{gmean(x):9.2f}" if x else f"{'-':>9s}" for x in sp.values()))
    # Correctness: every configuration should sample the same walk distribution.
    worst = 0
    for (ds, dist, cfg, mode), (pr, pc) in stats.items():
        ref = stats.get((ds, dist, "base", "gpu"))
        if ref:
            worst = max(worst, abs(pr - ref[0]), abs(pc - ref[1]))
    print(f"\nlargest P(return)/P(common-neighbor) gap to FlexiWalker: {worst:.4f}")
    for k, why in sorted(fail.items()):
        print("missing:", *k, why)


if __name__ == "__main__":
    main()
