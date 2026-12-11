#!/bin/bash
# ITS / ALS / RJS / RVS, GPU alone and CPU alone, on the small datasets
# (sampler_bench.cu). One process per (dataset, method); results/samplers/.
#   WALKER   walker to run (default Node2vec)
#   CAP_<ds> walker cap for a dataset (every k-th vertex); default: all vertices,
#            1M on the two web graphs, whose O(degree) steps average ~6K edges.
# Extra rows: gpu-flexi (FlexiWalker's per-vertex RJS/RVS choice) and
# cpu-rjs-ilv (hybrid_walk's CPU kernel: rejection with 64 interleaved walkers
# per thread and prefetching; --cratio 0 keeps it pure rejection).
cd "$(dirname "$0")"
CFG=${CFG:-$HOME/flexiwalker_data/configs}
DATASETS=${@:-com-youtube cit-Patents soc-LiveJournal1 com-orkut eu-2015-host arabic-2005}
WALKER=${WALKER:-Node2vec}
METHODS=${METHODS:-gpu-rjs gpu-rvs gpu-its gpu-als gpu-flexi cpu-rjs cpu-rvs cpu-its cpu-als cpu-rjs-ilv}
LIMIT=${LIMIT:-2400}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} OMP_PROC_BIND=true OMP_PLACES=cores
O=results/samplers; mkdir -p $O
for d in $DATASETS; do
  cap=0; case $d in eu-2015-host|arabic-2005) cap=1000000;; esac
  v=CAP_${d//-/_}; cap=${!v:-$cap}
  for m in $METHODS; do
    f=$O/$d.$WALKER.$m.txt
    if [ $m = cpu-rjs-ilv ]; then
      [ $cap = 0 ] || { echo "== $d $m skipped (hybrid_walk has no walker cap)"; continue; }
      timeout $LIMIT ./hybrid_walk_sb --config $CFG/$d.config --walker $WALKER --modes cpu --cratio 0 \
          --reps 3 > $f 2>&1
    else
      timeout $LIMIT ./sampler_bench --config $CFG/$d.config --walker $WALKER --method $m --tag $d \
          --max_walkers $cap > $f 2>&1
    fi
    echo "== $d $m rc=$? $(grep -h '^RESULT\|^cpu ' $f | tail -1 | grep -o 'msteps=[0-9.]*\|[0-9.]* Msteps/s')"
  done
done
echo "== all done"
