#!/bin/bash
# Builds the hybrid experiments against the FlexiWalker headers (run the
# pipeline first so include/generated/ exists). DEPS = prefix holding gflags.
set -e
cd "$(dirname "$0")"
DEPS=${DEPS:-$HOME/flexiwalker_data/deps}
ARCH=${ARCH:-121}
nvcc -O3 -std=c++17 -Xcompiler -O3,-fopenmp,-mcpu=native -o membench membench.cu -lgomp
walk() {  # walk <output> [extra nvcc flags]
  nvcc -std=c++17 "--generate-code=arch=compute_${ARCH},code=[compute_${ARCH},sm_${ARCH}]" \
    -O3 --expt-relaxed-constexpr -Xcompiler -fopenmp,-O3,-mcpu=native "${@:2}" \
    -I../../include -I"$DEPS/include" -L"$DEPS/lib" -Xlinker -rpath,"$DEPS/lib" \
    -o "$1" hybrid_walk.cu -lgflags -lcurand -lgomp
}
walk hybrid_walk &
walk hybrid_walk_nolazy -DFLEXI_NO_LAZY_ACCEPT &
wait
