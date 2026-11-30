#!/usr/bin/env bash
# Full run of the tabular foundation models on the rented GPU (see gpu/README.md).
#   bash gpu/run_gpu.sh                 # the five datasets, both models, seeds 0 1 2
#   MODELS="tabicl" bash gpu/run_gpu.sh # one model
# Only the five datasets of the paper: the held-out ones (imdb, news, spotify) must not be run (docs/HELDOUT.md).
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
MODELS=${MODELS:-"tabicl tabpfn"}
SEEDS=${SEEDS:-"0 1 2"}
for d in wages rossmann airbnb auimport vehicles; do          # small to large: a memory problem shows up last
  [ -f "data/$d.npz" ] || { echo "data/$d.npz is missing"; exit 1; }
  $PY gpu/run_fm.py --data "data/$d.npz" --models $MODELS --seeds $SEEDS --out results/fm 2>&1 | tee -a results/fm_log.txt
done
