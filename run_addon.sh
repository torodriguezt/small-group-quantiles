#!/usr/bin/env bash
# Two competitors added after the main runs, on the same episodes (experiments/run_addon.py), merged into COPIES of
# the main results, and the exports that the manuscript reads. Nothing in results/real_v06 or results/blackbox_v06
# is changed. Run it after run_v06.sh has finished its stages real and blackbox.
#
#   PY=.venv/bin/python WORKERS=8 bash run_addon.sh real blackbox merge tables export
#
# Stages
#   real       LQMM (the predictor of the R package lqmm), closed-form protocol            -> results/real_addon
#   blackbox   GPBoost with trees (tuned) and LQMM on the episodes of the black-box table  -> results/blackbox_addon
#   merge      experiments/merge_addon.py, after checking the controls                     -> results/*_v06_plus
#   tables     experiments/aggregate_v06.py --ref FAM1_BB on the merged folders            -> results/tables_v06_plus
#   export     the small files the manuscript reads: docs/tablas_paper.csv, docs/tablas_paper_extra.json,
#              docs/cells_v06.json (copy of the aggregated cells) and docs/sim_v06.jsonl.gz
#
# Use the same SEEDS, TAUS, BB_REPS and DATASETS as in run_v06.sh: the episodes depend on them.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
WORKERS=${WORKERS:-8}
SEEDS=${SEEDS:-"0 1 2"}
TAUS=${TAUS:-"0.05 0.5 0.95"}
BB_REPS=${BB_REPS:-3}
DATASETS=${DATASETS:-"airbnb auimport rossmann vehicles wages"}
SIM=${SIM:-results/sim_v06/sim.jsonl}

for stage in "$@"; do
  case "$stage" in
    real)
      for d in $DATASETS; do
        [ -f "data/$d.npz" ] || { echo "data/$d.npz not found: skipped"; continue; }
        $PY experiments/run_addon.py real --data "data/$d.npz" --taus $TAUS --seeds $SEEDS --workers "$WORKERS"
      done ;;
    blackbox)
      for d in $DATASETS; do
        [ -f "data/$d.npz" ] || { echo "data/$d.npz not found: skipped"; continue; }
        $PY experiments/run_addon.py blackbox --data "data/$d.npz" --taus $TAUS --seeds $SEEDS --reps "$BB_REPS" \
            --tune --workers "$WORKERS"
      done ;;
    merge)
      $PY experiments/merge_addon.py ;;
    tables)
      $PY experiments/aggregate_v06.py --ref FAM1_BB --real results/real_v06_plus --blackbox results/blackbox_v06_plus \
          --sim "$SIM" --out results/tables_v06_plus ;;
    export)
      $PY experiments/export_csv.py --tables results/tables_v06_plus --real results/real_v06_plus \
          --blackbox results/blackbox_v06_plus --sim "$SIM" --ref FAM1_BB --out docs/tablas_paper.csv
      $PY experiments/export_extra.py --blackbox results/blackbox_v06_plus --real results/real_v06_plus \
          --out docs/tablas_paper_extra.json
      cp results/tables_v06_plus/cells.json docs/cells_v06.json
      [ -f "$SIM" ] && gzip -c "$SIM" > docs/sim_v06.jsonl.gz
      ls -la docs/tablas_paper.csv docs/tablas_paper_extra.json docs/cells_v06.json docs/sim_v06.jsonl.gz 2>/dev/null ;;
    *)
      echo "unknown stage: $stage (use real, blackbox, merge, tables, export)"; exit 2 ;;
  esac
done
