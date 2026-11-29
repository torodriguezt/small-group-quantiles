#!/usr/bin/env bash
# Lanzador: prepara el entorno (.venv con Python 3.12) y corre las etapas de run_all.sh una por una,
# con un log y el tiempo real de cada etapa. Una etapa que falla no detiene las siguientes.
# Se puede relanzar: el entorno ya instalado y las corridas terminadas se saltan.
#
#   bash correr_todo.sh                   todas las etapas
#   bash correr_todo.sh blackbox tables   solo esas
#   WORKERS=6 bash correr_todo.sh         con 6 procesos (por defecto 8)
#
# Salidas: results/logs/resumen.txt (estado y segundos por etapa), results/logs/<etapa>.log,
#          results/logs/entorno.log y results/logs/versiones.txt.
set -uo pipefail
cd "$(dirname "$0")"

# que el portátil no se suspenda mientras corre
if [ -z "${SIN_SUSPENSION:-}" ] && command -v systemd-inhibit >/dev/null \
   && systemd-inhibit --what=idle:sleep true 2>/dev/null; then
  SIN_SUSPENSION=1 exec systemd-inhibit --what=idle:sleep --who=correr_todo --why="experimentos del paper" \
      bash "$0" "$@"
fi

WORKERS=${WORKERS:-8}
if [ "$#" -eq 0 ]; then
  set -- tests prep smoke sim real blackbox oneshot theory tables
fi
LOGS=results/logs
RESUMEN=$LOGS/resumen.txt
mkdir -p "$LOGS"
export PATH="$HOME/.local/bin:$PATH" MPLBACKEND=Agg PYTHONUNBUFFERED=1
VPY=$PWD/.venv/bin/python

# ---------------------------------------------------------------- entorno
entorno() {
  if ! command -v uv >/dev/null; then
    echo "instalando uv en ~/.local/bin"
    if command -v curl >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh
    else wget -qO- https://astral.sh/uv/install.sh | sh; fi
  fi
  [ -x "$VPY" ] || uv venv --python 3.12 .venv || return 1
  uv pip install --python "$VPY" "numpy>=1.24" "scipy>=1.10" "pandas>=1.5" pytest matplotlib || return 1
  # opcionales: el que no se instale se omite (run_blackbox.py lo avisa)
  uv pip install --python "$VPY" torch --index-url https://download.pytorch.org/whl/cpu \
      || echo "AVISO: no se pudo instalar torch"
  for lib in gpboost lightgbm catboost; do
    uv pip install --python "$VPY" "$lib" || echo "AVISO: no se pudo instalar $lib"
  done
  uv pip freeze --python "$VPY" > "$LOGS/versiones.txt"
}

echo "$(date '+%F %T')  ==== lanzamiento: $* (WORKERS=$WORKERS) ====" | tee -a "$RESUMEN"
if ! entorno > "$LOGS/entorno.log" 2>&1; then
  echo "$(date '+%F %T')  entorno   FALLO (ver $LOGS/entorno.log); no se corrió nada" | tee -a "$RESUMEN"
  exit 1
fi
faltan=$(grep -o "AVISO: no se pudo instalar [a-z]*" "$LOGS/entorno.log" | awk '{print $NF}' | sort -u | tr '\n' ' ')
echo "$(date '+%F %T')  entorno   OK${faltan:+ (sin: $faltan)}" | tee -a "$RESUMEN"

# ---------------------------------------------------------------- etapas
for s in "$@"; do
  t0=$(date +%s)
  echo "$(date '+%F %T')  $s  inicio" | tee -a "$RESUMEN"
  echo "=================== $(date '+%F %T') ===================" >> "$LOGS/$s.log"
  if PY="$VPY" WORKERS="$WORKERS" bash run_all.sh "$s" >> "$LOGS/$s.log" 2>&1; then
    estado=OK
  else
    estado="FALLO (ver $LOGS/$s.log)"
  fi
  echo "$(date '+%F %T')  $s  $estado  $(( $(date +%s) - t0 )) s" | tee -a "$RESUMEN"
done
echo "$(date '+%F %T')  ==== TERMINADO ====" | tee -a "$RESUMEN"
