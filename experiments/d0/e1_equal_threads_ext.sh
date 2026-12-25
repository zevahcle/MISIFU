#!/bin/bash
# Completes e1_equal_threads.sh on d0: GRAFT, and misi with k_s 256 on GloVe.
R=/mnt/raid/misi-strings; cd $R/misi || exit 1
export PYTHONPATH=$R/graft/python:$R/misi/python OMP_NUM_THREADS=16
r() { echo "## $(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg) :: $*"
      numactl --cpunodebind=0 --membind=0 ../venv/bin/python -u experiments/run_v4_e1_ext.py \
        --threads 16 --cooldown 5 "$@" || echo "FAILED: $*"; }
G="--data data/glove-200-angular.hdf5 --normalize"
r --data data/sift-128-euclidean.hdf5 --systems graft --prefix e1t16-d0
r $G --systems graft --prefix e1t16-d0
r $G --systems misi --seeds 1 2 3 4 5 --cov-iters 0 --ks 128 256 --C 50000 --prefix e1t16-d0x
echo "ALL DONE $(date '+%F %T')"; date > $R/e1-ext.DONE
