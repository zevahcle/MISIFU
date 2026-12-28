#!/bin/bash
cd "$(dirname "$0")/../.."
for d in glove sift; do t=timed-$d-m5-s1
  .venv/bin/python experiments/signature/timed.py --data $d --out experiments/results/signature/$t.json > logs/$t.log 2>&1; echo "$t exit $? $(date +%T)"; tail -3 logs/$t.log
done
