#!/bin/bash
# FlexiWalker Fig. 10 setup: weighted Node2Vec under power-law (Pareto alpha) and
# degree-based edge weights (gen_weights.py), FlexiWalker against ours.
# Usage: [CONFIGS="base erjs als"] [ABLATION=1] ./run_weights.sh [datasets...]
#   base : FlexiWalker, the original GPU kernel (-DFLEXI_NO_LAZY_ACCEPT, --pre=false)
#          with its profiled per-vertex eRJS/eRVS choice
#   erjs : the same kernel forced to rejection sampling everywhere (--gpu_ratio 0)
#   als  : ours, final version: lazy accept + alias proposals, GPU + CPU hybrid
# ABLATION=1 also runs the intermediate stages: opt (lazy accept only, GPU) and
# als in GPU-only mode. A configuration whose output already holds all its
# timed repetitions is skipped, so an interrupted sweep can be resumed.
cd "$(dirname "$0")"
CFG=$HOME/flexiwalker_data/configs/weights
# eu-2015-host is left out by default: eRJS alone needs minutes to hours per walk there.
DATASETS=${@:-com-youtube cit-Patents soc-LiveJournal1 com-orkut}
DISTS=${DISTS:-uniform a1.0 a2.0 a3.0 a4.0 degree}
CONFIGS=${CONFIGS:-base erjs als}
W=${WALKER:-Node2vec_weighted}
LIMIT=${LIMIT:-1800}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} OMP_PROC_BIND=true OMP_PLACES=cores
O=results/weights; mkdir -p $O
have() { local n; n=$(grep -cE "^$2 +rep=" "$1" 2>/dev/null); [ "${n:-0}" -ge "$3" ]; }  # have <file> <mode> <reps>
for d in $DATASETS; do
  R=3; case $d in eu-2015-host|arabic-2005) R=2;; esac
  for dist in $DISTS; do
    c="--config $CFG/$d.$dist.config --walker $W --reps $R"
    for cfg in $CONFIGS; do
      f=$O/$d.$dist.$W.$cfg.txt
      case $cfg in
        base) have $f gpu $R && continue
              timeout $LIMIT ./hybrid_walk_nolazy $c --pre=false --modes gpu > $f 2>&1;;
        erjs) have $f gpu $R && continue
              timeout $LIMIT ./hybrid_walk_nolazy $c --pre=false --modes gpu --gpu_ratio 0 > $f 2>&1;;
        als)  have $f hybrid $R && { [ -z "$ABLATION" ] || have $f gpu $R; } && continue
              timeout $LIMIT ./hybrid_walk $c --alias both --modes ${ABLATION:+gpu,}hybrid > $f 2>&1;;
        opt)  have $f gpu $R && continue
              timeout $LIMIT ./hybrid_walk $c --modes gpu > $f 2>&1;;
      esac
      echo "== $d $dist $cfg rc=$?"
    done
    [ -n "$ABLATION" ] && ! have $O/$d.$dist.$W.opt.txt gpu $R && {
      timeout $LIMIT ./hybrid_walk $c --modes gpu > $O/$d.$dist.$W.opt.txt 2>&1
      echo "== $d $dist opt rc=$?"; }
  done
done
echo "== all done"
