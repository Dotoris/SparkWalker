#!/usr/bin/env python3
"""Writes the power-law and degree-based edge weights of FlexiWalker's Fig. 10
experiment, plus one config per (dataset, distribution).

  ~/flexiwalker_data/venv/bin/python gen_weights.py [dataset ...]

Same definitions as data/generate_weight_per_graph.py (the generator shipped
with FlexiWalker), read with numpy instead of struct so the large graphs fit:
  powerlaw  np.random.pareto(alpha, E)                 -> <ds>_weight_a<alpha>.bin
  degree    float(degree of the edge's destination)    -> <ds>_weight_degree.bin
float32, one per edge, in _edge.bin order. Seeded, so reruns give the same file.
Configs go to ~/flexiwalker_data/configs/weights/<ds>.<dist>.config: the
dataset's own config with adjwgt replaced.
"""
import os
import sys

import numpy as np

ROOT = os.path.expanduser("~/flexiwalker_data")
DATASETS = sys.argv[1:] or ["com-youtube", "cit-Patents", "soc-LiveJournal1", "com-orkut", "eu-2015-host"]
ALPHAS = [1.0, 2.0, 3.0, 4.0]


def write_config(ds, dist, wpath):
    src = open(os.path.join(ROOT, "configs", f"{ds}.config")).read().splitlines()
    out = [f"adjwgt = {wpath}" if l.split("=")[0].strip() == "adjwgt" else l for l in src]
    with open(os.path.join(ROOT, "configs", "weights", f"{ds}.{dist}.config"), "w") as f:
        f.write("\n".join(out) + "\n")


def main():
    for ds in DATASETS:
        d = os.path.join(ROOT, ds)
        xadj = np.fromfile(os.path.join(d, f"{ds}_xadj.bin"), dtype=np.uint32)
        V, E = int(xadj[0]), int(xadj[1])
        rows = xadj[2:2 + V + 1].astype(np.int64)
        assert rows[-1] == E, (ds, rows[-1], E)
        write_config(ds, "uniform", os.path.join(d, f"{ds}_weight.bin"))
        for a in ALPHAS:
            path = os.path.join(d, f"{ds}_weight_a{a}.bin")
            if not os.path.exists(path):
                np.random.seed(1000 + int(a * 10))
                np.random.pareto(a, E).astype(np.float32).tofile(path)
            write_config(ds, f"a{a}", path)
        path = os.path.join(d, f"{ds}_weight_degree.bin")
        if not os.path.exists(path):
            deg = np.diff(rows).astype(np.float32)
            edge = np.fromfile(os.path.join(d, f"{ds}_edge.bin"), dtype=np.uint32)
            assert edge.size == E
            deg[edge].tofile(path)
        write_config(ds, "degree", path)
        print(f"{ds}: V={V} E={E} done", flush=True)


if __name__ == "__main__":
    main()
