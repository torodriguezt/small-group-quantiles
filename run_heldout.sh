#!/usr/bin/env bash
# Held-out datasets (docs/HELDOUT.md): the configuration of run_v06.sh, frozen, on three datasets that were not used
# to design the methods of v0.6. The kernel uses the backbone's prediction only (no covariate is named by hand).
#
#   PY=.venv/bin/python WORKERS=8 bash run_heldout.sh fetch prep real blackbox tables
#
# Outputs go to results/heldout/, apart from those of run_v06.sh. A run whose .json exists is skipped.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
WORKERS=${WORKERS:-8}
SEEDS=${SEEDS:-"0 1 2"}
TAUS=${TAUS:-"0.05 0.5 0.95"}
BB_REPS=${BB_REPS:-3}
DATASETS=${DATASETS:-"imdb news spotify"}
BACKBONES=${BACKBONES:-"T TQ N"}
BB_MODELS=${BB_MODELS:-"gpboost lightgbm catboost nn"}
OUT=results/heldout

for stage in "$@"; do
  case "$stage" in
    fetch)
      mkdir -p raw/heldout
      for f in imdb news spotify; do
        [ -f "raw/heldout/$f.csv.gz" ] || curl -s -L -o "raw/heldout/$f.csv.gz" \
          "https://raw.githubusercontent.com/fabsig/Compare_ML_HighCardinality_Categorical_Variables/main/data/$f.csv.gz"
      done ;;
    prep)
      $PY experiments/prep_heldout.py ;;
    real)
      for d in $DATASETS; do
        [ -f "data/$d.npz" ] || { echo "data/$d.npz not found: skipped"; continue; }
        $PY experiments/run_real_v06.py --data "data/$d.npz" --taus $TAUS --seeds $SEEDS --backbones $BACKBONES \
            --kernel F --workers "$WORKERS" --out "$OUT/real"
      done ;;
    blackbox)
      for d in $DATASETS; do
        [ -f "data/$d.npz" ] || { echo "data/$d.npz not found: skipped"; continue; }
        $PY experiments/run_blackbox_v06.py --data "data/$d.npz" --taus $TAUS --seeds $SEEDS --reps "$BB_REPS" \
            --backbones $BACKBONES --kernel F --models $BB_MODELS --tune --workers "$WORKERS" --out "$OUT/blackbox"
      done ;;
    tables)
      for ref in FAMK_F FAM1_BB; do
        $PY experiments/aggregate_v06.py --ref "$ref" --real "$OUT/real" --blackbox "$OUT/blackbox" \
            --sim "$OUT/none.jsonl" --out "$OUT/tables_$ref"
      done ;;
    *)
      echo "unknown stage: $stage (use fetch, prep, real, blackbox, tables)"; exit 2 ;;
  esac
done
