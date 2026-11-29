# Bitácora de ejecución

Qué difiere de lo que se escribió el 29 de noviembre de 2026, en orden cronológico.

## 2026-11-29 — antes de la primera corrida

Estado de la máquina (portátil, i5-12450H con 12 hilos, 14 GB de RAM):

- No existe el comando `python` (solo `python3`, versión 3.14), y `run_all.sh` usa `PY=python` por defecto.
- `python3` no trae `pip` ni `ensurepip`, y no hay ningún paquete instalado (ni numpy).
- No hay `curl` (sí `wget`), ni `conda`, ni `uv`.
- Faltan `raw/vehicles.csv` y `raw/rossmann-store-sales/`: con lo que hay en `raw/` salen 3 datasets
  (airbnb, wages, auimport) y el criterio "al menos 5 datasets" del punto de control no se puede cumplir.

Cambios:

| Archivo | Qué fallaba | Qué se cambió |
|---|---|---|
| `correr_todo.sh` (nuevo) | No había entorno ni intérprete `python`; `run_all.sh` se detiene en el primer error y no mide tiempos | Lanzador: instala `uv`, crea `.venv` con Python 3.12 (para evitar paquetes sin wheel de 3.14), instala `requirements.txt` (torch en versión CPU) y llama a `run_all.sh <etapa>` una etapa a la vez con `PY=.venv/bin/python`, guardando log y segundos por etapa en `results/logs/`. Una etapa que falla no detiene las demás. `run_all.sh` no se tocó |

Ningún archivo de `teb/`, `experiments/` ni `tests/` se ha modificado todavía.

## 2026-11-29 — datos crudos de vehículos y Rossmann

Tomás dejó `archive.zip` (vehículos) y `rossmann-store-sales.zip` en la raíz. Se descomprimieron en las rutas
que espera `run_all.sh`:

- `raw/vehicles.csv` (1.16 GB, fechado el 5 de noviembre de 2026; trae las columnas que pide `prep_vehicles`).
- `raw/rossmann-store-sales/` con `train.csv`, `store.csv`, `test.csv` y `sample_submission.csv`.

En Rossmann **no se juntan `train.csv` y `test.csv`**: el `test.csv` de Kaggle no tiene la columna `Sales`
(es el conjunto sin respuesta de la competencia), así que no sirve para evaluar. `prep_rossmann` usa solo
`train.csv` unido con `store.csv` por tienda, igual que el prototipo. En `train.csv` hay 844 338 días abiertos con
ventas positivas en 1 115 tiendas, el mismo número de tiendas que en la hoja de ruta.

| Archivo | Qué fallaba | Qué se cambió |
|---|---|---|
| `.gitignore` | Los `.zip` de la raíz (260 MB el de vehículos) no estaban ignorados y podían subirse a git | Se añadió `/*.zip` |

## 2026-11-29 — primera corrida: `tests`, `prep`, `smoke`

`tests` (19 pasan, 28 s), `prep` (10 s, 5 datasets) y `smoke` (57 s) salieron "OK" en `correr_todo.sh`, pero
**`smoke` ocultaba dos fallos**: `run_real.py` y `run_blackbox.py` atrapan la excepción de cada corrida, la
escriben en `<corrida>.error.txt` y terminan con código 0. Las tablas del smoke quedaron vacías
(`real cells: 0, black-box cells: 0`). Para saber si una etapa falló de verdad hay que buscar `FAILED` en su log
o archivos `*.error.txt` en `results/`.

| Archivo | Qué fallaba | Qué se cambió |
|---|---|---|
| `teb/baselines.py`, `lmm_fit` | `np.linalg.solve` daba `LinAlgError: Singular matrix` en el subconjunto de Airbnb del smoke (2000 anfitriones, 196 columnas, rango 190). Cuando no daba error devolvía coeficientes enormes: BLUP, 2STEP, AURORA, STACK y `FAM` (canal B) salían con pérdidas de +10⁴ % a +10¹⁵ % | `np.linalg.lstsq(A, bvec, rcond=1e-10)`: solución de norma mínima. Comprobado en 3 pliegues de ajuste de tamaño completo por dataset: en Wages, AU imports, Rossmann y vehículos las predicciones coinciden con las de `solve` (diferencia máxima 2·10⁻¹²). **En Airbnb no es un cambio neutro**: 2 de los 3 pliegues tienen rango 195 de 196 (una variable indicadora que solo aparece en los grupos retenidos), y ahí `solve` devolvía predicciones que difieren hasta en 2·10⁶. Sin el cambio, la corrida completa de Airbnb habría fallado o dado basura; con él, esa columna recibe coeficiente 0 |
| `teb/blackbox.py`, `GPBoostLinear` | GPBoost 1.8.0 fallaba en todos los pliegues (`The 'scale' parameter (= nan) is not > 0`) cuando X no tiene rango completo; pasa incluso en Wages (rango 52 de 53). Cambiar el valor inicial de la escala o centrar y no lo arregla | En `fit` se conservan las columnas linealmente independientes (QR con pivoteo) y `predict` usa las mismas. Mismo espacio columna, así que es el mismo modelo. En pliegues de tamaño completo conserva todas las columnas en Wages, AU imports, Rossmann y vehículos, y quita una (195 de 196) en 2 de 3 pliegues de Airbnb |

Comprobación tras los cambios (smoke de Airbnb, τ = 0.9): ninguna corrida falla y ningún método explota. GPBoost
con m = 1 tiene cobertura cruda de 0.51 (FL) y 0.57 (TKC): es lo que predice la ley k/(n+1) (k = 1, n = 1), no un
error de `predict`. Su cobertura dentro de la muestra fue 0.90 en Airbnb y en Wages. La revisión de m = 10 que pide
`docs/CODIGO.md` queda para la corrida completa, porque el smoke solo usa m = 1, 2, 3.

Tiempos del smoke por (nivel, semilla) con 1 proceso: datos reales 22 s; caja negra 52 s (V = 2, 1 repetición,
2000 grupos, sin `--tune`). La corrida completa usa V = 4, 3 repeticiones, todos los grupos y `--tune`, así que
esto no permite estimar el costo de `blackbox`.

La etapa `sim` ya estaba corriendo con el `lmm_fit` anterior. En los diseños simulados X tiene rango completo y
está bien condicionada, así que `solve` y `lstsq` dan lo mismo y no hace falta relanzarla. Las etapas `real` y
`blackbox` todavía no habían empezado: usarán el código corregido.

## 2026-11-29 — comprobación de tamaño real antes de `real` y `blackbox`

Corrida aparte en `results/check/` (no entra en las tablas finales): Wages completo, τ = 0.95, semilla 0, con los
dos arneses. Caja negra con 1 repetición, solo GPBoost y LightGBM, sin `--tune`. Motivo: en el smoke los modelos
de caja negra y BLUP le ganaban a `FAM` por 15–20 puntos y había que saber si era el arnés.

- **No es el arnés.** A tamaño real `FAM` es el mejor en las 5 celdas de la tabla de forma cerrada y en 3 de las 4
  celdas con suficientes grupos de la tabla de caja negra (en m = 2 gana 2STEP, −14.5 contra −11.9). La diferencia
  del smoke era de muestra pequeña (unos 1 200 filas de ajuste para 196 columnas).
- **GPBoost devuelve el cuantil y sigue la ley k/(m+1).** Cobertura cruda de GPB-FL con m = 1, 2, 3, 5, 10:
  0.51, 0.66, 0.73, 0.84, 0.88; la ley da 0.50, 0.67, 0.75, 0.83, 0.91. El estadístico de orden (`OS`) da 0.498,
  0.667, 0.750, 0.833, 0.912. Dentro de la muestra, en un pliegue completo de Airbnb a τ = 0.95, GPBoost cubre
  0.949 (FL) y 0.951 (TKC).
- **Cobertura de `FAM` por tamaño:** desviación máxima 0.003.
- **La tabla de caja negra es más ruidosa que la de forma cerrada.** Calibra el offset dentro de cada celda
  (pliegue, repetición, m) con la mitad de los grupos, y en Wages eso son 70–200 grupos por mitad. Para el mismo
  método las dos tablas difieren en varios puntos (BLUP con m = 2: −3.0 en una y −11.3 en la otra). No se cambió
  nada; la corrida completa promedia 3 repeticiones y 3 semillas.

Tiempos medidos (un proceso, con la simulación ocupando 8 núcleos):

| Qué | Tiempo |
|---|---|
| `run_real.py`, Wages, un (nivel, semilla) | 158 s |
| `run_blackbox.py`, Wages, un (nivel, semilla), 1 repetición, GPBoost + LightGBM, sin `--tune` | 386 s |
| Un ajuste de GPBoost en Wages (21 000 filas, 53 columnas) | 29 s (FL), 33 s (TKC) |
| Un ajuste de GPBoost en un pliegue completo de Airbnb (37 588 filas, 195 columnas) | 293 s (FL), 159 s (TKC) |
| Un ajuste de LightGBM en Wages | 2 s |

## 2026-11-29 — corrida completa terminada (06:22 → 12:37)

Ninguna corrida falló: 280/280 de simulación, 45/45 de `real` y 45/45 de `blackbox`; no hay `*.error.txt` fuera de
`results/smoke/` y `results/check/`. Se instalaron todas las librerías (GPBoost 1.8.0, LightGBM 4.7.0, CatBoost,
torch 2.15.0 CPU). Modelos omitidos: solo `gpboost_trees`, que viene desactivado por defecto (`BB_MODELS`).

Tiempos reales con `WORKERS=8` (i5-12450H, 12 hilos):

| Etapa | Segundos | Reloj |
|---|---|---|
| tests | 28 | |
| prep | 10 | |
| smoke | 57 | |
| sim | 7 800 | 2 h 10 min |
| real | 1 635 | 27 min |
| blackbox | 12 186 | 3 h 23 min |
| oneshot | 9 | |
| theory | 755 | 13 min |
| tables | 16 | |

### Nota sobre el criterio 1 (no se cambió el código)

`aggregate.py` evalúa el criterio 1 ("FAM a menos de 1 punto del mejor método") solo contra los métodos de forma
cerrada de `real_main.md`; los de caja negra no entran. Así sale 72/72. Si el "mejor método" incluye a los de
caja negra (tabla `blackbox.md`, mismos episodios), sale **32/69 (46%)**, por debajo del 85%. La diferencia la hace
`Emb-MLP`: FAM − Emb-MLP en puntos, por dataset (positivo = gana la red):

| Dataset | Media | Celdas con FAM > 1 punto peor | Peor caso |
|---|---|---|---|
| airbnb | −7.7 | 0/9 | −2.2 |
| auimport | +1.1 | 5/15 | +10.3 |
| rossmann | +1.1 | 9/15 | +6.7 |
| vehicles | +6.7 | 14/15 | +13.9 |
| wages | −1.2 | 7/15 | +3.4 |

Lo dejo anotado para que Tomás decida cuál es la definición correcta; con cualquiera de las dos el veredicto es
NO-GO, porque el criterio 2 tampoco se cumple (31% contra 40%).

## 2026-11-29 — copia de las salidas para revisión

Con autorización de Tomás, y como excepción a la regla de no subir `results/`, se copiaron las tablas `.md`, las
figuras, `theory_checks.txt`, `resumen.txt` y `versiones.txt` a `docs/corrida_2026-11-29/` (208 KB) para que otro
agente las revise. Los `.npz`, los `.json` por corrida y los logs se quedan fuera.
