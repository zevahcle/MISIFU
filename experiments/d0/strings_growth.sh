#!/bin/bash
# growth test: one NUMA node, 16 threads, one process per run; vote arms for
# seeds 1-3 first, GRAFT alone after them (its full-size builds are the longest)
R=/mnt/raid/misi-strings; cd $R/misi
export PYTHONPATH=$R/graft/python:$R/misi/python OMP_NUM_THREADS=16
P="numactl --cpunodebind=${NODE:-0} --membind=${NODE:-0} ../venv/bin/python -u experiments/strings_growth.py"
W=${WORK:-$R/growth}; O=${OUT:-experiments/results/strings/growth-d0}; fail=0
rm -f $W.DONE
$P prep $W || { echo "prep failed" > $W.DONE; exit 1; }
for arms in "fixed misi5 misi10" "graft"; do for s in ${SEEDS:-1 2 3}; do
  for n in ${NS:-100000 1000000 0}; do for a in $arms; do
    $P run $W $n $a $s $O || { echo "FAILED $n $a $s"; fail=1; }
  done; done; done; done
echo "finished fail=$fail $(date)" > $W.DONE
