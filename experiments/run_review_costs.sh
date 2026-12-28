#!/bin/bash
# Laptop, 10 threads to build; 45 s rest before every process.
P=.venv/bin/python; R=experiments/results/v4
for s in brute graft:64 graft:128 graft:256 hnswlib:64 hnswlib:128 hnswlib:256; do for d in sift glove; do sleep 45; $P experiments/review_costs.py inner $R/review-inner-m5.json $d 10 $s || echo FAILED $d $s; done; done
for d in sift glove; do for s in misi hnswlib graft; do sleep 45; $P experiments/review_costs.py costs $R/review-costs-m5.json $d 10 $s || echo FAILED $d $s; done; done
echo ALL DONE
