#!/bin/bash
cd "$(dirname "$0")/../.."
for d in glove sift; do t=nn-filter-$d-s1
  .venv/bin/python experiments/signature/nn_filter.py --data $d --out experiments/results/signature/$t.json > logs/$t.log 2>&1; echo "$t exit $? $(date +%T)"
done
