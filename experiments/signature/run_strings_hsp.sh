#!/bin/bash
cd "$(dirname "$0")/../.."
A="hsp near32-cov2 near64-cov2 near32-cov0 near64-cov0 misi-cov0"; B="misi-cov0 near64-cov0 near32-cov0 near64-cov2 near32-cov2 hsp"; O=$A
for r in 1 2; do [ $r = 2 ] && O=$B
  for s in $O; do .venv/bin/python experiments/signature/strings_hsp.py --system $s --out experiments/results/signature/strings-hsp/$s-r$r.json || echo "FAILED $s $r"; sleep 60; done; done; echo ALL DONE
