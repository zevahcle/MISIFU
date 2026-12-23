#!/bin/bash
# all 8.16M names, one seed: does a larger k_b or k_s lift misi's recall limit,
# and how do larger fixed pivot sets do? Reuses the growth test's WORK data.
R=/mnt/raid/misi-strings; cd $R/misi
export PYTHONPATH=$R/graft/python:$R/misi/python OMP_NUM_THREADS=16 KS=32,64,128
P="numactl --cpunodebind=0 --membind=0 ../venv/bin/python -u experiments/strings_growth.py"
W=$R/growth; O=${OUT:-experiments/results/strings/ceiling-d0}; D=${DONE:-$R/ceiling.DONE}; fail=0
rm -f $D
for a in ${ARMS:-misi5 misi5-kb48 misi5-kb64 misi10 misi10-kb48 misi10-kb64 fixed16000 fixed64000}; do
  $P run $W ${N:-0} $a ${SEED:-1} $O || { echo "FAILED $a"; fail=1; }
done
echo "finished fail=$fail $(date)" > $D
