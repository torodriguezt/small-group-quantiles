#!/bin/bash
# Crea .venv en esta carpeta con lo necesario para la Tabla 1 (solo CPU). Una sola vez:
#   bash instalar.sh
# Otro Python: PY=python3.11 bash instalar.sh (en wegener se usa 3.12).
set -eu
cd "$(dirname "$0")"
PY=${PY:-$(command -v python3.12 || command -v python3)}
echo "usando $($PY -V) ($PY)"
$PY -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
if [ "$(uname)" = Linux ]; then
  pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu \
    || pip install torch --index-url https://download.pytorch.org/whl/cpu
else
  pip install "torch==2.15.0" || pip install torch
fi
pip install -r requirements.txt
python -c "import torch, gpboost, lightgbm, numpy, scipy; print('torch', torch.__version__, 'gpboost', gpboost.__version__, 'lightgbm', lightgbm.__version__, 'numpy', numpy.__version__)"
echo "listo"
