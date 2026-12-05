#!/bin/bash
# En el portátil, dentro del repo: trae los resultados del servidor de emergencia a repo/results, donde los leen los
# scripts de las tablas (v0.8/scripts). ORIGEN es la carpeta emergencia del servidor, en formato de rsync:
#   bash emergencia/traer_resultados.sh usuario@servidor:/ruta/a/emergencia
# Para que los arrays de wegener salten lo ya hecho de la Tabla 1, después:
#   rsync -a repo/results/sim_G/sim_G_emerg_*.jsonl wegener:teb/results/sim_G/
set -eu
ORIGEN=${1:?uso: bash emergencia/traer_resultados.sh usuario@servidor:/ruta/a/emergencia}
R="$(dirname "$(cd "$(dirname "$0")" && pwd)")/results"
mkdir -p "$R/sim_G" "$R/sim_G_closed" "$R/main_modes"
rsync -av "$ORIGEN/results/sim_G/" "$R/sim_G/"
rsync -av "$ORIGEN/results/sim_G_closed/" "$R/sim_G_closed/"
rsync -av "$ORIGEN/results/main_modes/" "$R/main_modes/"
echo "listo. Tablas: cd v0.8 && python3 scripts/sim_by_G_table.py; python3 scripts/sim_closed_table.py; python3 scripts/modes_2x2.py"
