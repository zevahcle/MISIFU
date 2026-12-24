#!/bin/bash
# Completes run_e1_equal_threads.sh: misi with k_s 256 on GloVe, GRAFT builds.
cd "$(dirname "$0")/.." || exit 1
T=${THREADS:-10}; P=${PREFIX:-e1t10-m5}; C=${COOL:-45}; PY=${PY:-.venv/bin/python}
r() { echo "## $(date '+%F %T') :: $*"
      $PY experiments/run_v4_e1.py --threads "$T" --cooldown "$C" "$@" || echo "FAILED: $*"; }
G="--data data/glove-200-angular.hdf5 --normalize"
r --data data/sift-128-euclidean.hdf5 --systems graft --prefix "$P"
r $G --systems misi --seeds 1 2 3 --cov-iters 0 --ks 128 256 --C 50000 --prefix "${P}x"
r $G --systems graft --prefix "$P"
echo "ALL DONE $(date '+%F %T')"
