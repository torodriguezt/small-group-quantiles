#!/bin/bash
# Copia en codigo/ lo que estas corridas necesitan del repositorio (el paquete teb entero, los scripts de
# experiments/ y los tests). Se corre en el portátil, dentro del repo, cada vez que cambie el código:
#   bash emergencia/actualizar_codigo.sh
set -eu
E="$(cd "$(dirname "$0")" && pwd)"
R="$(dirname "$E")"
rm -rf "$E/codigo"
mkdir -p "$E/codigo/teb" "$E/codigo/experiments" "$E/codigo/tests"
cp "$R"/teb/*.py "$E/codigo/teb/"
for f in designs run_sim run_sim_G run_sim_heads main_closed; do cp "$R/experiments/$f.py" "$E/codigo/experiments/"; done
for f in run_plain test_sim_G test_family_mode test_main_closed; do cp "$R/tests/$f.py" "$E/codigo/tests/"; done
echo "codigo/ actualizado desde $R ($(ls "$E"/codigo/teb | wc -l | tr -d ' ') módulos de teb)"
