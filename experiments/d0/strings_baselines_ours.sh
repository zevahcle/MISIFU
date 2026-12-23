#!/bin/bash
# our half: one NUMA node, 8 cores / 16 threads
cd /mnt/raid/misi-strings/misi
export PYTHONPATH=/mnt/raid/misi-strings/graft/python:/mnt/raid/misi-strings/misi/python OMP_NUM_THREADS=16
numactl --cpunodebind=0 --membind=0 ../venv/bin/python -u experiments/strings_baselines.py \
  experiments/results/strings/baselines-geonames1m-ours-d0.json --threads 16 --group ours > ../ours.log 2>&1
echo "exit $?" > ../OURS_DONE
