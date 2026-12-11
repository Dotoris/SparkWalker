#!/bin/bash
# The four large graphs (uk-2005, twitter-2010, sk-2005, com-friendster): only
# what the performance figure needs, one process per measurement so that each
# fits in memory.
#   base : FlexiWalker's GPU kernel (original rejection test)
#   ours : our GPU kernel and GPU + CPU: lazy accept everywhere, the label
#          index for the Metapath walkers (see OPTS)
# Usage: ./run_large.sh [datasets...]
cd "$(dirname "$0")"
CFG=${CFG:-$HOME/flexiwalker_data/configs}
DATASETS=${@:-uk-2005 twitter-2010 sk-2005 com-friendster}
WALKERS=${WALKERS:-Node2vec Node2vec_weighted Metapath Metapath_weighted PPR_second}
LIMIT=${LIMIT:-1500}   # seconds per process (a run that exceeds it is reported as missing)
REPS=${REPS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} OMP_PROC_BIND=true OMP_PLACES=cores
mkdir -p results
for d in $DATASETS; do
  [ -f "$CFG/$d.config" ] || { echo "no config for $d"; continue; }
  for w in $WALKERS; do
    # No alias tables here: they add 8 bytes per edge to what the GPU touches,
    # and on this machine GPU random access collapses once a kernel touches
    # more than about 8 GB (see gpu_footprint.cu). The CPU starts with most of
    # the walkers (--reserve) because the GPU can be far slower on these graphs.
    OPTS=""
    case $w in Metapath*) OPTS="--label_index";; esac
    common="--config $CFG/$d.config --walker $w --reps $REPS --stats=false --lowmem"
    timeout $LIMIT ./hybrid_walk_nolazy $common --pre=false --modes gpu > "results/$d.$w.base.txt" 2>&1
    echo "== $d $w base rc=$?"
    timeout $LIMIT ./hybrid_walk $common $OPTS --modes gpu > "results/$d.$w.ours.txt" 2>&1
    echo "== $d $w ours gpu rc=$? ($OPTS)"
    timeout $LIMIT ./hybrid_walk $common $OPTS --modes hybrid --reserve 0.9 >> "results/$d.$w.ours.txt" 2>&1
    echo "== $d $w ours hybrid rc=$?"
  done
done
