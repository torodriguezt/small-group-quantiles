#!/bin/bash
# Los extras del 6 dic, en CPU, después de la Tabla 1 (o con los núcleos que esta deje libres):
#
#   bash correr_extras.sh prueba   tests nuevos + una corrida real chica de cada uno (sus resultados se reutilizan)
#   bash correr_extras.sh sim      (1) regla t, media encogida y HSS-tau en la simulación de la Tabla 1, con las mismas
#                                  semillas: run_sim_G.py --heads TRULE MEAN FAMPT FAM1 --models (4.200 registros, sin
#                                  modelos reajustados: unos segundos a pocos minutos cada uno)
#   bash correr_extras.sh modas    (2) y (3) la familia de modas entrenada con (3) y el 2x2 moda/media por verosimilitud
#                                  marginal o (3): main_closed.py --modes sobre los residuos guardados (54 corridas;
#                                  antes: bash emergencia/preparar_entradas.sh en el portátil)
#
# Mismo manejo que correr_tabla1.sh: segundo plano con nohup, log en logs/, reanudable (salta lo hecho).
# Variables: WORKERS, y para "sim" también REP0, REP1 y GS como en correr_tabla1.sh; PRIMER_PLANO=1.
set -u
cd "$(dirname "$0")"
MODO=${1:-}
case "$MODO" in prueba|sim|modas) ;; *) sed -n 2,16p "$0"; exit 2 ;; esac
[ -x .venv/bin/python ] || { echo "falta el entorno: bash instalar.sh"; exit 1; }
if [ "$MODO" != sim ] && [ ! -d entradas/bb_heads ]; then
  echo "faltan entradas/ (datos y residuos): en el portátil, bash emergencia/preparar_entradas.sh, y copia la carpeta"
  exit 1
fi
mkdir -p logs results/sim_G_closed results/main_modes
HOST=$(hostname -s)
LOG="logs/extras_${MODO}_${HOST}_$(date +%Y%m%d_%H%M%S).log"
if [ -z "${PRIMER_PLANO:-}" ]; then
  PRIMER_PLANO=1 nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "corriendo en segundo plano (pid $!). Log: $PWD/$LOG"
  echo "  seguir:  tail -f $PWD/$LOG"
  echo "  parar:   kill $!   (y luego pkill -f run_sim_G.py; pkill -f main_closed.py)"
  exit 0
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=.venv/bin/python
NCPU=$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)
if [ -r /proc/meminfo ]; then MEMGB=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
else MEMGB=$(( $(sysctl -n hw.memsize) / 1073741824 )); fi
DEF=$(( NCPU - 1 )); [ $(( MEMGB / 4 )) -lt $DEF ] && DEF=$(( MEMGB / 4 )); [ $DEF -lt 1 ] && DEF=1
WORKERS=${WORKERS:-$DEF}
echo "$(date) $HOST: $NCPU núcleos, ${MEMGB} GB, $WORKERS workers, modo $MODO"
SIMHEADS="--heads TRULE MEAN FAMPT FAM1 --models"
FIVE="entradas/data/airbnb.npz entradas/data/wages.npz entradas/data/auimport.npz entradas/data/vehicles.npz entradas/data/rossmann.npz"

case "$MODO" in
prueba)
  $PY -W ignore -c "
import sys; sys.path[:0] = ['codigo', 'codigo/experiments', 'codigo/tests']
import test_family_mode as A, test_main_closed as B, test_sim_G as C
for f in (A.test_closed_form_is_the_mode, A.test_one_observation_is_a_clipped_identity, A.test_ends, A.test_training,
          B.test_fixed_shape_keeps_the_level, B.test_modes_pair_with_the_ablations, C.test_closed_heads_pair_with_the_default_run):
    f(); print(f.__name__, 'ok', flush=True)
" || { echo "FALLARON LOS TESTS"; exit 1; }
  $PY -W ignore codigo/experiments/main_closed.py --modes --heads entradas/bb_heads --data entradas/data/wages.npz \
      --taus 0.5 --seeds 0 --workers 1 --out results/main_modes || { echo "FALLÓ main_closed --modes"; exit 1; }
  OUT="results/sim_G_closed/sim_G_closed_test_${HOST}.jsonl"
  $PY -W ignore codigo/experiments/run_sim_G.py --designs group_scale --taus 0.95 --reps 1 --Gtr 25 2000 \
      --workers $(( WORKERS < 2 ? WORKERS : 2 )) --out "$OUT" $SIMHEADS || { echo "FALLÓ run_sim_G con las cabezas cerradas"; exit 1; }
  $PY codigo/experiments/run_sim_G.py --report "$OUT" 2 || { echo "UN REGISTRO FALLÓ O FALTA"; exit 1; }
  ;;
sim)
  OUT="results/sim_G_closed/sim_G_closed_${HOST}_r${REP0:-0}-${REP1:-30}.jsonl"
  $PY -W ignore codigo/experiments/run_sim_G.py --first-rep "${REP0:-0}" --reps "${REP1:-30}" \
      --Gtr ${GS:-25 50 100 400 2000} --workers "$WORKERS" --out "$OUT" --done-from "results/sim_G_closed/*.jsonl" \
      $SIMHEADS || { echo "TERMINÓ CON ERROR"; exit 1; }
  ;;
modas)
  st=0
  $PY -W ignore codigo/experiments/main_closed.py --modes --heads entradas/bb_heads --data $FIVE \
      --workers "$WORKERS" --out results/main_modes || st=1
  $PY -W ignore codigo/experiments/main_closed.py --modes --heads entradas/ho_heads --data entradas/data/imdb.npz \
      --heldout --workers "$WORKERS" --out results/main_modes || st=1
  ls results/main_modes/*.error.txt 2>/dev/null && echo "hay corridas con error (results/main_modes/*.error.txt)"
  [ $st = 0 ] || { echo "TERMINÓ CON ERROR"; exit 1; }
  ;;
esac
echo "$(date) terminado"
