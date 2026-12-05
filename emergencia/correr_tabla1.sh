#!/bin/bash
# Tabla 1 de v0.8 (tab:sim-by-G) en un computador sin GPU. Es lo mismo que cluster/sim_G_test.slurm y los arrays de
# cluster/sim_G_array.slurm en wegener, pero en un solo proceso con WORKERS procesos hijos de un núcleo cada uno.
#
#   bash correr_tabla1.sh prueba    tests + un registro por G (group_scale, tau 0.95, rep 0) con los segundos de cada uno
#   bash correr_tabla1.sh todo      las 4.200 corridas (7 diseños x 4 niveles x 30 réplicas x 5 G)
#
# Corre en segundo plano (nohup); el log queda en logs/. Se puede cortar y volver a lanzar: salta lo que ya está en
# results/sim_G/. Las réplicas van en orden (todas las de rep 0, luego rep 1, ...), así que un corte deja réplicas enteras.
# Variables:
#   WORKERS=n        procesos en paralelo (por defecto: núcleos - 1, y como mucho RAM/4 GB)
#   REP0=a REP1=b    solo las réplicas a..b-1 (por defecto 0..30), para repartir con wegener sin pisarse
#   GS="25 50 100"   solo esos G (por defecto 25 50 100 400 2000)
#   PRIMER_PLANO=1   no mandar a segundo plano
set -u
cd "$(dirname "$0")"
MODO=${1:-}
case "$MODO" in prueba|todo) ;; *) sed -n 2,18p "$0"; exit 2 ;; esac
[ -x .venv/bin/python ] || { echo "falta el entorno: bash instalar.sh"; exit 1; }
mkdir -p logs results/sim_G
HOST=$(hostname -s)
LOG="logs/${MODO}_${HOST}_$(date +%Y%m%d_%H%M%S).log"
if [ -z "${PRIMER_PLANO:-}" ]; then
  PRIMER_PLANO=1 nohup bash "$0" "$@" > "$LOG" 2>&1 &
  echo "corriendo en segundo plano (pid $!). Log: $PWD/$LOG"
  echo "  seguir:  tail -f $PWD/$LOG"
  echo "  parar:   kill $!   (y luego pkill -f run_sim_G.py)"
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

if [ "$MODO" = prueba ]; then
  $PY -W ignore codigo/tests/run_plain.py codigo/tests/test_sim_G.py || { echo "FALLARON LOS TESTS"; exit 1; }
  OUT="results/sim_G/sim_G_emerg_test_${HOST}.jsonl"
  $PY -W ignore codigo/experiments/run_sim_G.py --designs group_scale --taus 0.95 --reps 1 \
      --Gtr 25 50 100 400 2000 --workers $(( WORKERS < 5 ? WORKERS : 5 )) --out "$OUT" || { echo "FALLÓ LA CORRIDA"; exit 1; }
  $PY codigo/experiments/run_sim_G.py --report "$OUT" 5 || { echo "UN REGISTRO FALLÓ O FALTA"; exit 1; }
else
  OUT="results/sim_G/sim_G_emerg_${HOST}_r${REP0:-0}-${REP1:-30}.jsonl"
  $PY -W ignore codigo/experiments/run_sim_G.py --first-rep "${REP0:-0}" --reps "${REP1:-30}" \
      --Gtr ${GS:-25 50 100 400 2000} --workers "$WORKERS" --out "$OUT" --done-from "results/sim_G/sim_G_*.jsonl" \
      || { echo "TERMINÓ CON ERROR"; exit 1; }
fi
echo "$(date) terminado"
