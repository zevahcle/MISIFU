#!/bin/bash
# Two rounds, the second in reverse order, so slow drift does not favour one system.
cd "$(dirname "$0")/../.."; R=experiments/results/signature/retime; mkdir -p $R
A="hsp near64-cov2 near32-cov2 near64-cov0 misi-cov0"; B="misi-cov0 near64-cov0 near32-cov2 near64-cov2 hsp"
for d in glove sift; do for r in 1 2; do [ $r = 1 ] && O=$A || O=$B
  for s in $O; do .venv/bin/python experiments/signature/retime.py --data $d --system $s --out $R/$d-$s-r$r.json || echo "FAILED $d $s $r"; sleep 60; done; done; done; echo ALL DONE
