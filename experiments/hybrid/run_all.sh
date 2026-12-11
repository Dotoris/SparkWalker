#!/bin/bash
# Every shipped walker, GPU-only / CPU-only / hybrid, on every prepared dataset.
# Usage: ./run_all.sh [config_dir] [datasets...]
#   base : original rejection test on the GPU (-DFLEXI_NO_LAZY_ACCEPT), CPU
#          kernel evaluating the full weight (--pre=false)
#   opt  : compiler-generated lazy accept + hoisted constants on both sides
#   idx  : opt + the generated label index on both devices (--label_index;
#          walkers the pipeline generated one for, i.e. the Metapath ones)
# "auto" rows are the profile-guided placement (CPU, GPU or both).
cd "$(dirname "$0")"
CFG=${1:-$HOME/flexiwalker_data/configs}; shift
DATASETS=${@:-com-youtube cit-Patents soc-LiveJournal1 com-orkut eu-2015-host arabic-2005}
WALKERS=${WALKERS:-Node2vec Node2vec_weighted Metapath Metapath_weighted PPR_second}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} OMP_PROC_BIND=true OMP_PLACES=cores
mkdir -p results
for d in $DATASETS; do
  for w in $WALKERS; do
    R=3; case $d in eu-2015-host|arabic-2005) R=2;; esac
    ./hybrid_walk_nolazy --config "$CFG/$d.config" --walker $w --reps $R --pre=false \
        --modes gpu,cpu,hybrid \
        > "results/$d.$w.base.txt" 2>&1
    ./hybrid_walk --config "$CFG/$d.config" --walker $w --reps $R \
        > "results/$d.$w.opt.txt" 2>&1
    case $w in Metapath*)
      ./hybrid_walk --config "$CFG/$d.config" --walker $w --reps $R --label_index \
          > "results/$d.$w.idx.txt" 2>&1;;
    esac
    # alc / als: idx (where there is one) + alias proposals on the CPU only /
    # on both devices, for walkers with a static weight factor.
    case $w in *_weighted)
      for cfg in alc:cpu als:both; do
        ./hybrid_walk --config "$CFG/$d.config" --walker $w --reps $R --label_index \
            --alias ${cfg#*:} > "results/$d.$w.${cfg%:*}.txt" 2>&1
      done;;
    esac
    echo "== $d $w done"
  done
done
