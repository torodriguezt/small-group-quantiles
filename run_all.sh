#!/usr/bin/env bash
# Weeks 1-3 of the roadmap, in order. Nothing here has been executed yet: start with the stages "tests" and "smoke".
#
#   bash run_all.sh                      every stage
#   bash run_all.sh tests smoke          only these stages
#   WORKERS=32 bash run_all.sh sim real  with 32 processes
#
# Stages: tests smoke prep sim real blackbox oneshot theory tables
# Every stage can be relaunched: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
WORKERS=${WORKERS:-8}
DATA=${DATA:-data}
RES=${RES:-results}
RAW=${RAW:-raw}
SEEDS=${SEEDS:-"0 1 2"}
TAUS=${TAUS:-"0.05 0.5 0.95"}
SIM_TAUS=${SIM_TAUS:-"0.1 0.5 0.9 0.95"}
SIM_REPS=${SIM_REPS:-10}
BB_REPS=${BB_REPS:-3}
BB_MODELS=${BB_MODELS:-"gpboost lightgbm catboost nn"}

# raw files (override with environment variables)
VEHICLES=${VEHICLES:-$RAW/vehicles.csv}
ROSSMANN=${ROSSMANN:-$RAW/rossmann-store-sales}
AIRBNB=${AIRBNB:-$RAW/airbnb.csv.gz}
WAGES=${WAGES:-$RAW/wages.csv.gz}
AUIMPORT=${AUIMPORT:-$RAW/au_anual_import_commodity.csv.gz}
WINE=${WINE:-$RAW/winemag-data-130k-v2.csv}
FLIGHTS=${FLIGHTS:-$RAW/flights.csv}
AIRBNB_INSIDE=${AIRBNB_INSIDE:-$RAW/listings.csv.gz}

datasets() { ls "$DATA"/*.npz 2>/dev/null || true; }

stage_tests() {
  $PY -m pytest tests -q
}

stage_smoke() {
  $PY experiments/run_sim.py --smoke --out "$RES/smoke/sim.jsonl" --workers 2
  first=$(datasets | head -n 1)
  if [ -n "$first" ]; then
    $PY experiments/run_real.py --data "$first" --smoke --out "$RES/smoke/real" --workers 1
    $PY experiments/run_blackbox.py --data "$first" --smoke --out "$RES/smoke/blackbox" --workers 1
    $PY experiments/aggregate.py --real "$RES/smoke/real" --blackbox "$RES/smoke/blackbox" \
        --sim "$RES/smoke/sim.jsonl" --out "$RES/smoke/tables" --min-groups 50 --boot 200
  else
    echo "smoke: no dataset in $DATA yet (run the stage 'prep'); only the simulation was checked"
  fi
}

prep_one() {  # preset, source, output name
  if [ -e "$2" ]; then
    [ -f "$DATA/$3.npz" ] || $PY experiments/prep_data.py "$1" --src "$2" --out "$DATA/$3.npz"
  else
    echo "prep: $2 not found, skipping $3"
  fi
}

stage_prep() {
  mkdir -p "$DATA"
  prep_one vehicles      "$VEHICLES"      vehicles
  prep_one rossmann      "$ROSSMANN"      rossmann
  prep_one airbnb_bench  "$AIRBNB"        airbnb
  prep_one wages         "$WAGES"         wages
  prep_one auimport      "$AUIMPORT"      auimport
  prep_one wine          "$WINE"          wine
  prep_one flights       "$FLIGHTS"       flights
  prep_one airbnb_inside "$AIRBNB_INSIDE" airbnb_inside
  echo "datasets ready:"; datasets
}

stage_sim() {
  $PY experiments/run_sim.py --taus $SIM_TAUS --reps "$SIM_REPS" --workers "$WORKERS" --out "$RES/sim/sim.jsonl"
}

stage_real() {
  for f in $(datasets); do
    $PY experiments/run_real.py --data "$f" --taus $TAUS --seeds $SEEDS --workers "$WORKERS" --out "$RES/real"
  done
}

stage_blackbox() {
  for f in $(datasets); do
    $PY experiments/run_blackbox.py --data "$f" --taus $TAUS --seeds $SEEDS --reps "$BB_REPS" \
        --models $BB_MODELS --tune --workers "$WORKERS" --out "$RES/blackbox"
  done
}

stage_oneshot() {
  if [ -n "$(datasets)" ]; then
    $PY experiments/oneshot_curve.py --data $(datasets) --out "$RES/oneshot"
  else
    echo "oneshot: no dataset in $DATA"
  fi
}

stage_theory() {
  mkdir -p "$RES/theory"
  $PY experiments/theory_checks.py | tee "$RES/theory/theory_checks.txt"
}

stage_tables() {
  $PY experiments/aggregate.py --real "$RES/real" --blackbox "$RES/blackbox" --sim "$RES/sim/sim.jsonl" \
      --out "$RES/tables"
  $PY experiments/figures.py --tables "$RES/tables" --oneshot "$RES/oneshot" --out "$RES/figures" \
      || echo "figures skipped (matplotlib missing or no data)"
  echo; cat "$RES/tables/checkpoint.md"
}

if [ "$#" -eq 0 ]; then
  set -- tests smoke prep sim real blackbox oneshot theory tables
fi
for s in "$@"; do
  echo "=================== stage: $s ==================="
  "stage_$s"
done
