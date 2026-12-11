#!/bin/bash
# Large graphs, Metapath walkers, ours (GPU + CPU) WITHOUT the label index, so the
# large-graph comparison uses the same optimizations as the ablation and the
# mid-size graphs. Same commands as run_large.sh (cudaMalloc, "ours" hybrid) and
# run_um.sh (cudaMallocManaged, "hybrid") minus --label_index.
# Usage: ./run_large_noidx.sh [datasets...]   output: results/large_noidx/<ds>.<walker>.<malloc|um>.txt
cd "$(dirname "$0")"
CFG=${CFG:-$HOME/flexiwalker_data/configs}
DATASETS=${@:-uk-2005 sk-2005 twitter-2010}
WALKERS=${WALKERS:-Metapath Metapath_weighted}
LIMIT=${LIMIT:-3600}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} OMP_PROC_BIND=true OMP_PLACES=cores
O=results/large_noidx; mkdir -p $O
has_result() { grep -qE '^hybrid +rep=' "$1" 2>/dev/null; }
for d in $DATASETS; do
  for w in $WALKERS; do
    common="--config $CFG/$d.config --walker $w --reps 1 --stats=false --lowmem"
    for p in malloc um; do
      f=$O/$d.$w.$p.txt
      has_result $f && continue
      s=$(date +%s)
      case $p in
        malloc) timeout $LIMIT ./hybrid_walk $common --modes hybrid --reserve 0.9 > $f 2>&1;;
        um)     timeout $LIMIT ./hybrid_walk $common --umgraph --modes hybrid > $f 2>&1;;
      esac
      echo "== $d $w $p rc=$? after $(( $(date +%s) - s )) s"
    done
  done
done
echo "== all done"
