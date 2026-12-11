#!/usr/bin/env python3
"""Table of results/samplers/*.txt (run_samplers.sh): best Msteps/s per
dataset and method, the winner per device, and the walk statistics."""
import glob
import os
import re
import sys

ORDER = ["com-youtube", "cit-Patents", "soc-LiveJournal1", "com-orkut", "eu-2015-host", "arabic-2005"]
GPU = ["gpu-its", "gpu-als", "gpu-rjs", "gpu-rvs"]
CPU = ["cpu-its", "cpu-als", "cpu-rjs", "cpu-rvs"]
REF = ["gpu-flexi", "cpu-rjs-ilv"]


def load(D, walker="Node2vec"):
    """best[(ds, method)] = best Msteps/s; stats[(ds, method)] = (P(return),
    P(common-neighbor)); walkers[ds] = walks per run; note[(ds, method)] = why
    a run has no number. Only files of the given walker are read."""
    best, stats, walkers, note = {}, {}, {}, {}
    for f in glob.glob(os.path.join(D, f"*.{walker}.*.txt")):
        ds, _, m = os.path.basename(f)[:-4].split(".", 2)
        txt = open(f).read()
        vals = [float(x) for x in re.findall(r"^RESULT .*?msteps=([0-9.]+)", txt, re.M)]
        vals += [float(x) for x in re.findall(r"^cpu\s+rep=\d+ .*?([0-9.]+) Msteps/s", txt, re.M)]
        w = re.search(r"walkers=(\d+)", txt)
        if w: walkers[ds] = int(w.group(1))
        s = re.search(r"\[stats[^\]]*\].*?P\(return\)=([0-9.]+)\s+P\(common-neighbor\)=([0-9.]+)", txt)
        if s: stats[(ds, m)] = (float(s.group(1)), float(s.group(2)))
        if vals: best[(ds, m)] = max(vals)
        elif "Terminated" in txt or not txt.strip() or "RESULT" not in txt:
            note[(ds, m)] = "timeout/fail"
    datasets = [d for d in ORDER if any(k[0] == d for k in best)] + \
               sorted({k[0] for k in best} - set(ORDER))
    return best, stats, walkers, note, datasets


def main():
    D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__) or ".", "results/samplers")
    best, stats, walkers, note, datasets = load(D, sys.argv[2] if len(sys.argv) > 2 else "Node2vec")

    def cell(ds, m):
        if (ds, m) in best: return f"{best[(ds, m)]:9.1f}"
        return f"{note.get((ds, m), '-'):>9s}"

    hdr = "dataset            walkers  | " + " ".join(f"{m:>9s}" for m in GPU) + " | " + \
          " ".join(f"{m:>9s}" for m in CPU) + " | " + " ".join(f"{m:>11s}" for m in REF)
    print("Best Msteps/s (higher is better)")
    print(hdr)
    print("-" * len(hdr))
    for ds in datasets:
        print(f"{ds:18s} {walkers.get(ds, 0):>8d}  | " + " ".join(cell(ds, m) for m in GPU) + " | " +
              " ".join(cell(ds, m) for m in CPU) + " | " + " ".join(f"{cell(ds, m):>11s}" for m in REF))

    print("\nRanking per device (speed relative to the device's best of the four)")
    for ds in datasets:
        for dev, ms in (("GPU", GPU), ("CPU", CPU)):
            got = [(best[(ds, m)], m) for m in ms if (ds, m) in best]
            if not got: continue
            top = max(got)[0]
            print(f"  {ds:18s} {dev}: " + "  ".join(f"{m[4:].upper()} {v/top:5.3f}" for v, m in sorted(got, reverse=True)))

    print("\nWalk statistics (P(return), P(common-neighbor)) per method")
    for ds in datasets:
        row = [f"{m}={stats[(ds, m)][0]:.4f}/{stats[(ds, m)][1]:.4f}" for m in GPU + CPU + REF if (ds, m) in stats]
        print(f"  {ds}: " + "  ".join(row))

if __name__ == "__main__":
    main()
