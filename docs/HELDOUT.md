# Datasets apartados: protocolo congelado (30 de noviembre de 2026)

Escrito **antes** de pasar ningún método por estos datos. Sirve para decidir si la familia con pesos (`FAMK_F`) entra al método del paper o se queda como extensión. Si algo de aquí se cambia después de ver resultados, hay que anotarlo abajo con fecha y motivo.

## Por qué

El backbone elegido por criterio y los pesos por fila de soporte se diseñaron el 30 de noviembre mirando los resultados de la semilla 0 en cinco datasets (Airbnb, AU import, Rossmann, vehículos, Wages). Las tres semillas de esos mismos datasets no son una confirmación independiente. Estos tres sí.

## Datos

Tres archivos del benchmark de Sigrist (2023) que no se habían usado. Respuesta y grupo, como en su `run_experiments.R`; como la familia maneja un solo factor de agrupación, las otras variables categóricas del benchmark se descartan.

| Dataset | Filas | Grupos | Con una sola fila | Grupos con 2+ / 4+ / 11+ filas | Respuesta | Grupo | Covariables |
|---|---|---|---|---|---|---|---|
| `imdb` | 88,360 | 38,190 directores | 65 % | 13,464 / 5,205 / 1,094 | `score` | `director_id` | 159 |
| `news` | 81,634 | 5,475 fuentes | 37 % | 3,476 / 2,160 / 1,075 | `log(Facebook + 1)` | `source_id` | 175 |
| `spotify` | 28,356 | 10,693 artistas | 61 % | 4,197 / 1,703 / 412 | `danceability` | `artist_id` | 14 |

Descartado: `poverty` (respuesta binaria). `InstEval` no está en esa carpeta. Preparación: `experiments/prep_heldout.py` (qué columnas se quitan está en su cabecera). Los archivos crudos se bajan con la etapa `fetch` a `raw/heldout/` y no se suben a git.

## Configuración (la de `run_v06.sh`, sin tocar nada)

- Niveles 0.05, 0.5 y 0.95; tamaños de soporte 1, 2, 3, 5 y 10; tres asignaciones de folds (semillas 0, 1, 2); V = 4.
- Backbones candidatos: A, B, T, TQ, N. Camino de la forma `pc`.
- Pesos: **solo `--kernel F`** (distancia en la predicción del backbone). No se nombra ninguna covariable índice, aunque `news` y `spotify` tengan fecha.
- Cajas negras: las mismas, con `--tune`.
- Celda: (dataset, nivel, tamaño) con al menos 200 grupos.

```
PY=.venv/bin/python WORKERS=8 bash run_heldout.sh fetch prep real blackbox tables
```

Salidas en `results/heldout/` (aparte de las de `run_v06.sh`); las tablas salen dos veces, con `FAMK_F` y con `FAM1_BB` como método de referencia.

## Qué se mira, y qué se decide con ello

1. **Pesos contra sin pesos** (`FAMK_F` contra `FAM1_BB`, mismos episodios, etapa `real`): diferencia media de pérdida relativa, y número de celdas en que `FAMK_F` es significativamente mejor y peor (bootstrap por grupos).
   - Pasa si la diferencia media no es positiva (no empeora) y las celdas significativamente peores no superan el 5 % del total.
   - Estos datasets no son paneles: lo esperable es un empate. Un empate cuenta como "pasa"; lo que descarta los pesos es que hagan daño.
2. **Contra las cajas negras** (etapa `blackbox`): los criterios 1, 1b y 2 de `aggregate_v06.py`, con cada una de las dos referencias. Esto no decide sobre los pesos; dice si el método, con o sin ellos, se sostiene fuera de los datos donde se diseñó.
3. **Cobertura** tras el offset por tamaño: desviación máxima.

Los resultados se reportan salgan como salgan, también si `FAM1_BB` pierde contra la red en estos datos.

## Cambios posteriores al protocolo

(ninguno)
