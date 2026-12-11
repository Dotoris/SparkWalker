#!/bin/bash
# The large-graph runs of run_large.sh with the GPU's copy of the graph in
# managed memory (--umgraph) instead of cudaMalloc. cudaMalloc memory loses
# ~100x in random-access throughput once a kernel touches more than ~8-12 GB
# (address translation; see tlb_probe.cu), managed memory does not.
#   base   : FlexiWalker's GPU kernel (original rejection test)
#   gpu    : our GPU kernel
#   hybrid : our GPU + CPU, GPU share profiled by the pilot (default --reserve)
# Usage: ./run_um.sh [datasets...]   output: results/um/<dataset>.<walker>.<cfg>.txt
#
# Resumable: a run whose output already holds a result is skipped. A run that
# hit LIMIT leaves <output>.timeout and is retried once, last, with LONG_LIMIT
# (as run_long.sh did). A run whose output exists without a result and without
# that marker was interrupted (e.g. killed for memory) and is retried after
# the others.
cd "$(dirname "$0")"
CFG=${CFG:-$HOME/flexiwalker_data/configs}
DATASETS=${@:-twitter-2010 com-friendster sk-2005 uk-2005}
WALKERS=${WALKERS:-Node2vec Node2vec_weighted Metapath Metapath_weighted PPR_second}
LIMIT=${LIMIT:-3600}
LONG_LIMIT=${LONG_LIMIT:-14400}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} OMP_PROC_BIND=true OMP_PLACES=cores
mkdir -p results/um

has_result() { grep -qE '^(gpu|hybrid) +rep=' "$1" 2>/dev/null; }

run() {  # run DATASET WALKER CFG LIMIT
  local d=$1 w=$2 cfg=$3 lim=$4 o=results/um/$1.$2.$3 opts="" cmd s rc
  case $w in Metapath*) opts="--label_index";; esac
  local common="--config $CFG/$d.config --walker $w --reps 1 --stats=false --lowmem --umgraph"
  case $cfg in
    base)   cmd="./hybrid_walk_nolazy $common --pre=false --modes gpu";;
    gpu)    cmd="./hybrid_walk $common $opts --modes gpu";;
    hybrid) cmd="./hybrid_walk $common $opts --modes hybrid";;
  esac
  s=$(date +%s)
  timeout "$lim" $cmd > $o.txt 2>&1
  rc=$?
  echo "== $d $w $cfg rc=$rc after $(( $(date +%s) - s )) s"
  if [ $rc = 124 ]; then touch $o.timeout; else rm -f $o.timeout; fi
}

interrupted=()
for d in $DATASETS; do
  for w in $WALKERS; do
    for cfg in base gpu hybrid; do
      o=results/um/$d.$w.$cfg
      has_result $o.txt && continue
      [ -e $o.timeout ] && continue
      if [ -e $o.txt ]; then interrupted+=("$d $w $cfg"); continue; fi
      run $d $w $cfg $LIMIT
    done
  done
done
for r in "${interrupted[@]}"; do run $r $LIMIT; done
for t in results/um/*.timeout; do
  [ -e "$t" ] || continue
  IFS=. read -r d w cfg _ <<< "$(basename "$t")"
  case " $DATASETS " in *" $d "*) ;; *) continue;; esac
  has_result results/um/$d.$w.$cfg.txt || run $d $w $cfg $LONG_LIMIT
done
echo "== all done"
