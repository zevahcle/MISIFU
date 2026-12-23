#!/bin/bash
# NMSLIB half: starts when our half is done, same socket and threads
while [ ! -e /mnt/raid/misi-strings/OURS_DONE ]; do sleep 20; done
sleep 240   # let the load average fall below the script's limit
cd /mnt/raid/misi-strings/misi
export PYTHONPATH=/mnt/raid/misi-strings/graft/python:/mnt/raid/misi-strings/misi/python OMP_NUM_THREADS=16
numactl --cpunodebind=0 --membind=0 ../venv/bin/python -u experiments/strings_baselines.py \
  experiments/results/strings/baselines-geonames1m-nmslib-d0.json --threads 16 --group nmslib > ../nms.log 2>&1
echo "exit $?" > ../NMS_DONE
