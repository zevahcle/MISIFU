#!/bin/bash
# 10^6 vectors on d0: every system on the same 16 threads of socket 0.
# PART=ours: misi (5 seeds) and hnswlib.  PART=napp: NMSLIB NAPP, after ours.
R=/mnt/raid/misi-strings; cd $R/misi || exit 1
PART=${PART:?ours or napp}; PREFIX=${PREFIX:-e1t16-d0}; PY=${PY:-../venv/bin/python}
export PYTHONPATH=$R/graft/python:$R/misi/python OMP_NUM_THREADS=16
r() { echo "## $(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg) :: $*"
      numactl --cpunodebind=0 --membind=0 $PY -u experiments/run_v4_e1.py \
        --threads 16 --prefix "$PREFIX" --cooldown 5 "$@" || echo "FAILED: $*"; }
[ $PART = napp ] && while [ ! -e $R/e1-ours.DONE ]; do sleep 20; done
for ds in "data/sift-128-euclidean.hdf5" "data/glove-200-angular.hdf5 --normalize"; do
  if [ $PART = ours ]; then r --data $ds --systems misi hnswlib
  else r --data $ds --systems napp; fi
done
echo "ALL DONE $(date '+%F %T')"; date > $R/e1-$PART.DONE
