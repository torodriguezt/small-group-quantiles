#!/bin/bash
# En el portátil, dentro del repo: copia a entradas/ lo que necesita "correr_extras.sh modas" (unos 440 MB): los seis
# datasets y los residuos guardados por la corrida de las cabezas (results/bb_heads y, para IMDb, results/ho_heads).
# La Tabla 1 y "correr_extras.sh sim" no lo necesitan: simulan sus datos.
#   bash emergencia/preparar_entradas.sh
set -eu
E="$(cd "$(dirname "$0")" && pwd)"
R="$(dirname "$E")"
mkdir -p "$E/entradas/data" "$E/entradas/bb_heads" "$E/entradas/ho_heads"
for d in airbnb wages auimport vehicles rossmann imdb; do cp "$R/data/$d.npz" "$E/entradas/data/"; done
for d in airbnb wages auimport vehicles rossmann; do cp "$R"/results/bb_heads/${d}_tau*_seed*.* "$E/entradas/bb_heads/"; done
cp "$R"/results/ho_heads/imdb_tau*_seed*.* "$E/entradas/ho_heads/"
n1=$(ls "$E/entradas/bb_heads" | wc -l | tr -d ' '); n2=$(ls "$E/entradas/ho_heads" | wc -l | tr -d ' ')
echo "entradas/: $(ls "$E/entradas/data" | wc -l | tr -d ' ') datasets, bb_heads $n1 archivos (deben ser 135), ho_heads $n2 (deben ser 27)"
[ "$n1" = 135 ] && [ "$n2" = 27 ] || { echo "FALTAN ARCHIVOS"; exit 1; }
du -sh "$E/entradas"
