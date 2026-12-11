#!/usr/bin/env python3
"""Tabulates results/*.txt written by run_all.sh.

Configurations: base (original rejection test), opt (generated lazy accept),
idx (opt + generated label index on both devices, Metapath walkers),
alc / als (idx + alias proposals on the CPU only / on both devices, weighted
walkers), aln (opt + alias proposals on both devices without the label index,
Metapath_weighted; measured separately, for the ablation). "auto" is the placement the
pilot chose (see the placement column of summary.csv).

For every walker and dataset prints the median throughput (million walk steps
per second) of each configuration and its speedup over the original GPU
kernel ("GPU" in the base configuration). Writes results/summary.csv as well.
"""
import csv
import glob
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = re.compile(
    r"^(gpu|cpu|hybrid|auto)\s+rep=\d+\s+time=\s*([\d.]+) ms\s+steps=(\d+)\s+([\d.]+) Msteps/s"
    r"\s+\(gpu\s+([\d.]+)% of walkers")
WALKERS = ["Node2vec", "Node2vec_weighted", "Metapath", "Metapath_weighted", "PPR_second"]
ORDER = ["com-youtube", "cit-Patents", "soc-LiveJournal1", "com-orkut",
         "eu-2015-host", "arabic-2005", "uk-2005", "twitter-2010", "sk-2005",
         "com-friendster"]


PICKS = {}  # (dataset, walker, cfg) -> what the pilot chose for "auto"


def load():
    out = {}  # (dataset, walker, cfg, mode) -> (median Msteps/s, median gpu share)
    for path in glob.glob(os.path.join(HERE, "results", "*.txt")):
        dataset, walker, cfg, _ = os.path.basename(path).rsplit(".", 3)
        runs = {}
        pick = None
        with open(path) as f:
            for line in f:
                if line.startswith("[placement]"):
                    pick = line.rsplit("->", 1)[1].strip()
                m = LINE.match(line)
                if m:
                    runs.setdefault(m.group(1), []).append(
                        (float(m.group(4)), float(m.group(5))))
        if pick:
            PICKS[(dataset, walker, cfg)] = pick
        for mode, v in runs.items():
            out[(dataset, walker, cfg, mode)] = (
                statistics.median(x[0] for x in v),
                statistics.median(x[1] for x in v))
    # run_long.sh: large-graph runs that hit run_large.sh's time limit, rerun
    # with a longer one. <tag> is base (FlexiWalker), gpu or hybrid ("ours").
    for path in glob.glob(os.path.join(HERE, "results", "long", "*.txt")):
        dataset, walker, tag, _ = os.path.basename(path).rsplit(".", 3)
        cfg = "base" if tag == "base" else "ours"
        with open(path) as f:
            for line in f:
                m = LINE.match(line)
                if m and (dataset, walker, cfg, m.group(1)) not in out:
                    out[(dataset, walker, cfg, m.group(1))] = (
                        float(m.group(4)), float(m.group(5)))
    return out


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    r = load()
    if not r:
        sys.exit("no results found; run ./run_all.sh first")
    cols = [("GPU", "base", "gpu"), ("CPU", "base", "cpu"), ("hybrid", "base", "hybrid"),
            ("GPU opt", "opt", "gpu"), ("CPU opt", "opt", "cpu"),
            ("hybrid opt", "opt", "hybrid"), ("auto opt", "opt", "auto"),
            ("GPU idx", "idx", "gpu"), ("CPU idx", "idx", "cpu"), ("hybrid idx", "idx", "hybrid"),
            ("auto idx", "idx", "auto"),
            ("CPU alc", "alc", "cpu"), ("hybrid alc", "alc", "hybrid"),
            ("GPU als", "als", "gpu"), ("CPU als", "als", "cpu"),
            ("hybrid als", "als", "hybrid"), ("auto als", "als", "auto"),
            ("GPU aln", "aln", "gpu"), ("CPU aln", "aln", "cpu"),
            ("hybrid aln", "aln", "hybrid"), ("auto aln", "aln", "auto"),
            # run_large.sh: the options that fit in memory on the large graphs
            ("GPU ours", "ours", "gpu"), ("hybrid ours", "ours", "hybrid")]
    rows = []
    for w in WALKERS:
        print(f"\n{w}   (million steps/s, median of 3; x = vs GPU base)")
        print(f"{'dataset':18s}" + "".join(f"{c[0]:>19s}" for c in cols))
        ratios = {c[0]: [] for c in cols}
        for d in ORDER + sorted({k[0] for k in r} - set(ORDER)):
            base = r.get((d, w, "base", "gpu"))
            if not base:
                continue
            line = f"{d:18s}"
            for name, cfg, mode in cols:
                v = r.get((d, w, cfg, mode))
                if not v:
                    line += f"{'-':>19s}"
                    continue
                line += f"{v[0]:10.1f} ({v[0] / base[0]:4.2f}x) "
                ratios[name].append(v[0] / base[0])
                rows.append(dict(walker=w, dataset=d, config=name,
                                 msteps_per_s=round(v[0], 2),
                                 speedup_vs_gpu=round(v[0] / base[0], 3),
                                 gpu_walker_share_pct=v[1],
                                 placement=PICKS.get((d, w, cfg), "") if mode == "auto" else ""))
            print(line)
        print(f"{'geomean':18s}" + "".join(
            f"{'':10s} ({gmean(x):4.2f}x) " if x else f"{'-':>19s}" for x in ratios.values()))
    with open(os.path.join(HERE, "results", "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
