#!/usr/bin/env bash
# Stages of v0.6 after the revision of 30 Nov 2026 (docs/V06.md): the family on backbones without the group and with
# one temperature per support row, against every black box on the same episodes.
#
#   PY=.venv/bin/python WORKERS=8 bash run_v06.sh real blackbox tables
#
# Stages
#   real       experiments/run_real_v06.py      closed-form methods, 3 levels x 3 fold assignments  -> results/real_v06
#   blackbox   experiments/run_blackbox_v06.py  GPBoost, LightGBM, CatBoost and networks, tuned,
#                                               plus the methods of v0.6 on the same episodes        -> results/blackbox_v06
#   tables     experiments/aggregate_v06.py     tables and checkpoint (criteria 1, 1b, 2, 3)         -> results/tables_v06
#
# A run whose .json exists is skipped, so every stage can be relaunched. Needs data/<name>.npz (bash run_all.sh prep).
#
# Environment: PY (python), WORKERS (8), SEEDS ("0 1 2"), TAUS ("0.05 0.5 0.95"), BB_REPS (3),
#   DATASETS ("airbnb auimport rossmann vehicles wages"), BACKBONES ("T TQ N"), REF (FAMK), BB_MODELS (all installed).
#
# The index covariate of the kernel head Z is the time of a panel (or the age of the car); Airbnb has none and gets
# the kernel in the backbone's prediction only. Change index_of to add a dataset.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
WORKERS=${WORKERS:-8}
SEEDS=${SEEDS:-"0 1 2"}
TAUS=${TAUS:-"0.05 0.5 0.95"}
BB_REPS=${BB_REPS:-3}
DATASETS=${DATASETS:-"airbnb auimport rossmann vehicles wages"}
BACKBONES=${BACKBONES:-"T TQ N"}
REF=${REF:-FAMK}
BB_MODELS=${BB_MODELS:-"gpboost lightgbm catboost nn"}

index_of() {
  case "$1" in
    auimport|wages) echo t ;;
    rossmann) echo trend ;;
    vehicles) echo age ;;
    *) echo "" ;;
  esac
}

kernel_args() {
  idx=$(index_of "$1")
  if [ -n "$idx" ]; then echo "--kernel F Z --index $idx"; else echo "--kernel F"; fi
}

for stage in "$@"; do
  case "$stage" in
    real)
      for d in $DATASETS; do
        [ -f "data/$d.npz" ] || { echo "data/$d.npz not found: skipped"; continue; }
        $PY experiments/run_real_v06.py --data "data/$d.npz" --taus $TAUS --seeds $SEEDS --backbones $BACKBONES \
            $(kernel_args "$d") --workers "$WORKERS"
      done ;;
    blackbox)
      for d in $DATASETS; do
        [ -f "data/$d.npz" ] || { echo "data/$d.npz not found: skipped"; continue; }
        $PY experiments/run_blackbox_v06.py --data "data/$d.npz" --taus $TAUS --seeds $SEEDS --reps "$BB_REPS" \
            --backbones $BACKBONES $(kernel_args "$d") --models $BB_MODELS --tune --workers "$WORKERS"
      done ;;
    tables)
      $PY experiments/aggregate_v06.py --ref "$REF" ;;
    *)
      echo "unknown stage: $stage (use real, blackbox, tables)"; exit 2 ;;
  esac
done
