#!/bin/bash
# 10^6 comparison with ONE thread count for every system, blocks of the three
# systems interleaved, the same rest before every build and sweep.
# THREADS=10 PREFIX=e1t10-m5 bash experiments/run_e1_equal_threads.sh
cd "$(dirname "$0")/.." || exit 1
T=${THREADS:-10}; P=${PREFIX:-e1t10-m5}; C=${COOL:-45}; PY=${PY:-.venv/bin/python}
r() { echo "## $(date '+%F %T') load $(uptime | sed 's/.*averages*: //') :: $*"
      $PY experiments/run_v4_e1.py --threads "$T" --prefix "$P" --cooldown "$C" "$@" || echo "FAILED: $*"; }
for ds in "data/sift-128-euclidean.hdf5" "data/glove-200-angular.hdf5 --normalize"; do
  r --data $ds --systems napp --pivots 2000
  r --data $ds --systems misi --seeds 1
  r --data $ds --systems hnswlib --M 16
  r --data $ds --systems napp --pivots 8000
  r --data $ds --systems misi --seeds 2
  r --data $ds --systems hnswlib --M 32
  r --data $ds --systems napp --pivots 32000
  r --data $ds --systems misi --seeds 3
done
echo "ALL DONE $(date '+%F %T')"
