#!/bin/bash
cd "$(dirname "$0")/../.."
for spec in "glove 1 2" "glove 1 0" "glove 2 2" "glove 2 0" "sift 1 2"; do set -- $spec
  t=reverse-hsp2-$1-s$2-cov$3
  .venv/bin/python experiments/signature/reverse_hsp.py --data $1 --seed $2 --cov $3 --Ks 64 256 --out experiments/results/signature/$t.json > logs/$t.log 2>&1
  echo "$t exit $? $(date +%T)"
done
