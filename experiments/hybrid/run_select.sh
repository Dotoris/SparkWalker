#!/bin/bash
# Sampler selection and profiled CPU/GPU split, hybrid mode, every dataset.
#   ref   : standard binary, best earlier configuration (fixed first-launch split)
#   split : new binary, same samplers, profiled split
#   model : new binary, profiled split + per-vertex sampler selection (--prop model)
# Small graphs also report CPU-only; large ones reuse the "ours" hybrid run as ref.
cd "$(dirname "$0")"
CFG=${CFG:-$HOME/flexiwalker_data/configs}
SMALL=${SMALL:-com-youtube cit-Patents soc-LiveJournal1 com-orkut eu-2015-host arabic-2005}
LARGE=${LARGE:-uk-2005 twitter-2010 sk-2005 com-friendster}
WALKERS=${WALKERS:-Node2vec Node2vec_weighted Metapath Metapath_weighted PPR_second}
LIMIT=${LIMIT:-1500}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} OMP_PROC_BIND=true OMP_PLACES=cores
O=results/sel; mkdir -p $O
for d in $SMALL; do
  for w in $WALKERS; do
    R=3; case $d in eu-2015-host|arabic-2005) R=2;; esac
    OPTS="--label_index"; case $w in *_weighted) OPTS="$OPTS --alias both";; esac
    c="--config $CFG/$d.config --walker $w --reps $R --modes cpu,hybrid $OPTS"
    timeout 3600 ./hybrid_walk $c > $O/$d.$w.ref.txt 2>&1;                    a=$?
    timeout 3600 ./hybrid_walk_sel $c > $O/$d.$w.split.txt 2>&1;              b=$?
    timeout 3600 ./hybrid_walk_sel $c --prop model > $O/$d.$w.model.txt 2>&1; echo "== $d $w rc=$a/$b/$?"
  done
done
for d in $LARGE; do
  grep -qs "^hybrid" results/$d.Node2vec.ours.txt || { echo "skip $d (no earlier hybrid result)"; continue; }
  for w in $WALKERS; do
    OPTS=""; case $w in Metapath*) OPTS="--label_index";; esac
    c="--config $CFG/$d.config --walker $w --reps 1 --stats=false --lowmem --modes hybrid $OPTS"
    timeout $LIMIT ./hybrid_walk_sel $c > $O/$d.$w.split.txt 2>&1;              b=$?
    # CPU alias tables add ~12 bytes per edge of host memory: not on the two largest graphs.
    case $d.$w in twitter-2010.*_weighted|com-friendster.*_weighted) echo "== $d $w rc=$b/skipped"; continue;; esac
    timeout $LIMIT ./hybrid_walk_sel $c --prop model > $O/$d.$w.model.txt 2>&1; echo "== $d $w rc=$b/$?"
  done
done
echo "== all done"
