#!/bin/sh
# First parameter sweep on SIFT1M: vary k_b at alpha=1%, vary alpha at k_b=32.
# Each run saves its JSON under experiments/results/.
set -e
PY=${PY:-.venv/bin/python}
$PY experiments/run_annb.py --alpha 0.01 --k-b 16 --k-s 16 32 64 --scoring count idf
$PY experiments/run_annb.py --alpha 0.01 --k-b 64 --k-s 64 128 --scoring count idf
$PY experiments/run_annb.py --alpha 0.005 --k-b 32 --k-s 32 64 128 --scoring count idf
$PY experiments/run_annb.py --alpha 0.02  --k-b 32 --k-s 32 64 128 --scoring count idf
