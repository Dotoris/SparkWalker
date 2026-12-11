#!/bin/bash
# The twitter-2010 / com-friendster measurements that the 1,500 s limit cut off
# or that were never reached, with a much larger limit. Same binaries and
# options as run_large.sh; results go to results/long/ (nothing is overwritten).
# Hybrid runs first: they are the fastest and the ones the figures miss most.
cd "$(dirname "$0")"
CFG=${CFG:-$HOME/flexiwalker_data/configs}
LIMIT=${LIMIT:-14400}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} OMP_PROC_BIND=true OMP_PLACES=cores
O=results/long; mkdir -p $O
JOBS="com-friendster:Metapath_weighted:hybrid com-friendster:PPR_second:hybrid twitter-2010:PPR_second:hybrid
twitter-2010:Node2vec_weighted:gpu com-friendster:Node2vec_weighted:gpu twitter-2010:PPR_second:gpu com-friendster:PPR_second:gpu
com-friendster:Node2vec:base twitter-2010:Node2vec_weighted:base com-friendster:Node2vec_weighted:base twitter-2010:PPR_second:base com-friendster:PPR_second:base"
for j in $JOBS; do
  IFS=: read d w kind <<< "$j"
  OPTS=""; case $w in Metapath*) OPTS="--label_index";; esac
  common="--config $CFG/$d.config --walker $w --reps 1 --stats=false --lowmem"
  t0=$(date +%s)
  case $kind in
    base)   timeout $LIMIT ./hybrid_walk_nolazy $common --pre=false --modes gpu > $O/$d.$w.base.txt 2>&1;;
    gpu)    timeout $LIMIT ./hybrid_walk $common $OPTS --modes gpu > $O/$d.$w.gpu.txt 2>&1;;
    hybrid) timeout $LIMIT ./hybrid_walk $common $OPTS --modes hybrid --reserve 0.9 > $O/$d.$w.hybrid.txt 2>&1;;
  esac
  echo "== $d $w $kind rc=$? after $(( $(date +%s) - t0 )) s"
done
echo "== all done"
