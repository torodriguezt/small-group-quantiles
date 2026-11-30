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

## 2026-11-30 — revisión del NO-GO (otra máquina, rama local `teb-v06`, sin commit)

Hecha en el portátil de Tomás (Apple M2, 8 núcleos; Python 3.9, torch 2.8, LightGBM 4.6; sin GPBoost ni CatBoost),
con los cinco datasets preparados de nuevo con `experiments/prep_data.py` (mismas filas y grupos que en la corrida
del 29). Todo lo de esta entrada usa **una sola asignación de folds (semilla 0)** y los episodios de
`run_blackbox.py`, de modo que cada método se compara con `Emb-MLP` en los mismos episodios. Las salidas están en
`results/diag/` (no se sube a git); los scripts sueltos y las tablas, en `Sheaf/v0.6/exploracion_v07/` del
portátil.

### Qué se buscó y qué se encontró

- **Fuga a favor de la red: no hay.** En `run_blackbox.py` la fila de consulta nunca entra al ajuste (soporte y
  consulta salen de un mismo sorteo sin reemplazo y los grupos de prueba no están en los folds de ajuste), todos
  los métodos se puntúan en los mismos episodios y reciben el mismo offset. La ventaja de `Emb-MLP` se reproduce
  aquí: `FAM` queda a 1 punto o mejor que la mejor de `Emb-MLP` y LightGBM en 30 de 66 celdas (45 %; en la corrida
  del 29, contra todas las cajas negras, 32 de 69).
- **Error en un baseline, a favor de `FAM`:** `LightGBMQuantile` no veía los grupos con pocas filas (tabla de
  abajo). Explica el salto entre m = 2 y m = 3 de la columna LightGBM de `corrida_2026-11-29/blackbox.md`
  (AU import y Rossmann, τ = 0.5: −0.1 % y −3.6 % con m = 2; −59.3 % y −44.1 % con m = 3). **Esa columna no vale
  para m = 1 y 2.**
- **Por qué gana la red.** (a) La parte fija de `FAM` es lineal: en vehículos un LightGBM sin el grupo ya le gana
  con una fila de soporte. (b) El efecto de grupo no es constante: en AU import y Wages (paneles) deriva con el
  tiempo, y en vehículos con la edad; la red lo aprende con el embedding y `FAM` trata el soporte como
  intercambiable. Un predictor lineal con intercepto aleatorio más un proceso OU en el tiempo, sobre los residuos
  de la regresión agrupada, ya supera a la red a la mediana con m ≥ 2 en AU import, y la iguala o supera en Wages.

### Cambios en el código

| Archivo | Qué fallaba o faltaba | Qué se cambió |
|---|---|---|
| `teb/blackbox.py`, `LightGBMQuantile` | Una categoría con menos filas que `min_data_in_bin` (3 por defecto) se junta con los faltantes, y una con menos filas que `cat_smooth` (10) queda fuera de los cortes categóricos. Con el ajuste elegido por `--tune` (`cat_smooth = 1`) los grupos de prueba con 1 o 2 filas de soporte eran invisibles | `min_data_in_bin = 1`; los bins de la columna del grupo se suben con `max_bin_by_feature` (las covariables conservan 255) en lugar de `max_bin` para todas; una entrada más en `TUNE_GRID` con `max_cat_threshold = 256`. Comprobado en AU import, τ = 0.5, fold 0, con el ajuste `min_child_samples = 5, cat_smooth = 1, cat_l2 = 1`: m = 1 y 2 pasan de −0.3 % y −0.1 % a −46.5 % y −59.6 % (−49.0 % y −61.1 % con la entrada nueva de la rejilla) |
| `experiments/aggregate.py`, `checkpoint` | El criterio 1 solo comparaba contra los métodos de forma cerrada (ya anotado el 29) | Fila nueva **1b**: en las celdas de la tabla de caja negra, el método debe quedar además a 1 punto de la mejor caja negra en esos mismos episodios. El veredicto exige 1 y 1b. Las etiquetas usan el nombre del método de referencia |
| `experiments/run_blackbox.py` | No guardaba los parámetros ajustados de cada fold | El `.json` trae `folds`, como el de `run_real.py` |
| `teb/backbones.py` (nuevo) | — | Backbones sin el grupo ajustados fuera de muestra: LightGBM cuadrático (`T`), LightGBM al nivel τ (`TQ`), MLP al nivel τ (`N`) |
| `teb/family_kernel.py` (nuevo), `tests/test_family_kernel.py` | — | La familia con una temperatura por fila de soporte (pesos por cercanía a la consulta); media posterior ponderada exacta, comprobada contra cuadratura |
| `teb/pipeline_v06.py`, `experiments/run_blackbox_v06.py`, `run_real_v06.py`, `aggregate_v06.py` | — | Opciones `--backbones`, `--kernel`, `--index`, `--only`; métodos `TREEQ`, `MLP0`, `FAM1_TQ`, `FAM1_N`, `FAM1_BB`, `FAMK_F`, `FAMK_Z`, `FAMK`. Descritos en `docs/V06.md` |

Ningún método de la corrida del 29 cambió de definición; lo nuevo son métodos añadidos y el baseline corregido.

### Resultado con backbones sin el grupo (semilla 0, 66 celdas con al menos 200 grupos)

| Método | Pérdida relativa media (%) | Celdas a 1 punto o mejor que `Emb-MLP` | Celdas a 1 punto o mejor que la mejor caja negra (`Emb-MLP`, LightGBM corregido) |
|---|---|---|---|
| `Emb-MLP` | −32.1 | — | 52/66 |
| LightGBM (corregido) | −29.9 | 27/66 | 27/66 |
| `FAM` (v0.5) | −31.9 | 33/66 | 30/66 |
| `FAM1` (v0.6, backbone lineal) | −31.9 | 34/66 | 31/66 |
| `FAM1_T` | −33.2 | 41/66 | 37/66 |
| `FAM1_TQ` | −34.9 | 53/66 | 50/66 |
| `FAM1_N` | −32.8 | 44/66 | 38/66 |
| `FAM1_BB` (backbone elegido por el criterio de entrenamiento) | −35.0 | 53/66 | 51/66 |

Por dataset, `FAM1_BB` frente a `Emb-MLP` (pérdida relativa media): vehículos −28.9 contra −25.7 (`FAM` de v0.5:
−20.2); Rossmann −41.6 contra −38.7; Wages −15.5 contra −12.1; Airbnb −24.3 contra −16.7; AU import −56.6 contra
−57.3 (ahí no hay covariables aparte del año: el backbone no puede ayudar).

### Resultado con el método integrado (semilla 0, mismas 66 celdas, mismos episodios)

`FAMK` = backbone elegido por el criterio de entrenamiento (`--backbones T TQ`) más una temperatura por fila de
soporte (`--kernel F Z`; índice `t` en AU import y Wages, `trend` en Rossmann, `age` en vehículos, ninguno en
Airbnb). Rivales para "mejor rival": `Emb-MLP`, LightGBM corregido, BLUP, dos pasos, TEB y los backbones solos.

| | `FAM` (v0.5) | `FAM1_BB` | `FAMK_F` (sin nombrar covariable) | `FAMK` |
|---|---|---|---|---|
| Pérdida relativa media (%) | −31.9 | −35.0 | −36.3 | −36.7 |
| Celdas a 1 punto o mejor que el mejor rival | 26/66 (39 %) | 48/66 (73 %) | 55/66 (83 %) | 56/66 (85 %) |
| Celdas donde gana por 2 puntos o más al mejor de BLUP y dos pasos | 30/66 (45 %) | 53/66 (80 %) | 56/66 (85 %) | 57/66 (86 %) |
| Contra `Emb-MLP`: celdas significativamente mejor / peor | 20 / 21 | 33 / 8 | 39 / 2 | 42 / 2 |
| Contra LightGBM: celdas significativamente mejor / peor | 34 / 16 | 47 / 6 | 56 / 2 | 58 / 2 |

Pérdida relativa media por dataset (`FAMK` / `FAM` de v0.5 / `Emb-MLP` / LightGBM): Airbnb −25.5 / −23.8 / −16.7 /
−15.9; AU import −59.5 / −56.7 / −57.3 / −54.9; Rossmann −42.0 / −39.4 / −38.7 / −36.5; vehículos −30.8 / −20.2 /
−25.7 / −21.7; Wages −17.3 / −12.3 / −12.1 / −10.9.

Las 10 celdas donde `FAMK` queda a más de 1 punto del mejor rival: seis de Rossmann (tres a τ = 0.05 y una a
τ = 0.95 contra la red, dos a la mediana con m = 5 y 10 contra LightGBM), vehículos con m = 10 (mediana contra la
red; τ = 0.95 contra TEB), Airbnb τ = 0.05 m = 2 (TEB) y AU import τ = 0.05 m = 1 (dos pasos). La cobertura tras
el offset se desvía como mucho 0.024 del nivel; el máximo está en Rossmann, donde cada celda de calibración de la
tabla de caja negra tiene unas 28 puntuaciones.

Comprobación con la tarea de **pronóstico** (la consulta es la fila más reciente de las m + 1; AU import y Wages,
τ = 0.5): el orden se mantiene. Con m = 5, familia ponderada −66.7 % y −21.2 %; red (el mejor de dos valores de
`weight_decay`) −64.2 % y −16.5 %; familia sin pesos −56.1 % y −15.0 %.

### Lo que no está verificado

- Una sola semilla y una sola máquina. Las celdas de Rossmann en la tabla de caja negra son ruidosas.
- GPBoost y CatBoost no se corrieron con los métodos nuevos (no están instalados en el portátil). `gpboost_trees`
  (árboles más intercepto aleatorio) es el competidor más cercano a `FAM1_T` y sigue desactivado por defecto.
- La red es la de la corrida del 29 (embedding de dimensión 8, dos capas de 64, `weight_decay` elegido entre cinco).
- Las dos piezas nuevas se diseñaron mirando estos cinco datasets. Hace falta probarlas en datasets que no se
  usaron para diseñarlas.
- La elección del backbone compara residuos dentro de muestra (lineales) con residuos de ajuste cruzado (árboles,
  MLP): favorece un poco al lineal.
- `run_real_v06.py` y `aggregate_v06.py` con las opciones nuevas solo se ejecutaron en modo de humo.

Para repetirlo con tres semillas y todas las cajas negras: `PY=.venv/bin/python WORKERS=8 bash run_v06.sh real
blackbox tables` (ver `docs/V06.md`).

## 2026-12-01 — dos comparadores más, dos diseños de simulación y exportación para el manuscrito

Escrito en el portátil de escritura (macOS, Python 3.9, gpboost 1.8.0), sin tocar los resultados de la corrida.

### Código nuevo o cambiado

| Archivo | Qué se añadió |
|---|---|
| `teb/rules_extra.py` | `blp_ald`, `ald_moments`, `add_lqmm`: el predictor de efectos del paquete lqmm (mejor predictor lineal bajo errores de Laplace asimétricos, con las escalas de la verosimilitud marginal exacta). Método `LQMM` |
| `teb/blackbox.py`, `GPBoostTrees` | Valores por defecto regularizados (árboles de profundidad 3, paso 0.01, 300 rondas) y rejilla de ajuste `GPBtree-FL`. Antes nunca se había ejecutado |
| `experiments/run_blackbox.py` | `GPBtree-FL` entra en `--tune` (tres líneas). Ningún otro modelo cambia |
| `experiments/run_addon.py` (nuevo) | Corrida aparte: `LQMM` y `GPBtree-FL` sobre los mismos episodios, ajustando por fold solo lo que necesitan |
| `experiments/merge_addon.py` (nuevo) | Une esas columnas a copias de los resultados (`results/*_v06_plus`) tras comprobar los controles |
| `experiments/export_extra.py` (nuevo) | `docs/tablas_paper_extra.json`: cobertura en tamaño natural, cruce, ancho de banda y qué backbone se eligió |
| `experiments/designs.py` | Diseños `skew_effects` y `small_var`, al final de `DESIGNS` (las semillas de los otros no cambian) |
| `experiments/run_sim_v06.py` | La simulación puntúa además `LQMM` |
| `experiments/aggregate_v06.py` | `LQMM` en el orden de las tablas |
| `run_addon.sh` (nuevo) | Etapas `real blackbox merge tables export` |
| `README.md` | Se quitó la sección de historia; la etiqueta local `em-inla-final` se borró (su commit, `6c6a719`, sigue en el historial) |

### Qué se ejecutó

- `blp_ald`: media y varianza del error comprobadas por simulación; pendiente e intercepto iguales a los de una
  regresión del efecto sobre la media del soporte (0.036 y 0.273 contra 0.036 y 0.272).
- `run_addon.py real --smoke` y `run_real_v06.py --smoke` en Wages, y `merge_addon.py`: los controles (pooled, BLUP,
  OS, MODE_EB, EB) coinciden a 1e-8, así que los episodios y los ajustes son los mismos.
- `run_addon.py blackbox --smoke` y `run_blackbox_v06.py --smoke --models lightgbm` en Wages, fusión, y después
  `aggregate_v06.py --ref FAM1_BB` y `export_csv.py` sobre las carpetas fusionadas: las dos columnas nuevas llegan
  al CSV con sus intervalos pareados contra `FAM1_BB`.
- `export_extra.py` sobre los episodios de la semilla 0 (`results/diag/bb`): reproduce la tabla de diagnósticos
  del manuscrito.
- Diseños nuevos: cobertura del cuantil verdadero 0.949 al nivel 0.95; los demás diseños dan los mismos datos que
  antes para una misma semilla.

### GPBoost con árboles: hay que ajustarlo

En 2.000 grupos de Wages (nivel 0.9, pérdida tras un desplazamiento común, relativa a la regresión agrupada):
GPBoost lineal −11.9 %; árboles de profundidad 6 con paso 0.05: +80 % con 300 rondas y peor con 1.000 (la parte fija se sobreajusta: su desviación típica pasa de 0.42 a 1.00, con la respuesta
en 0.48); árboles de profundidad 3, paso 0.01, 50 filas por hoja: −19.3 % con 300 rondas, −13.4 % con 1.000. Al
nivel 0.5: lineal −13.6 %, árboles pequeños −17.6 %. Por eso los valores por defecto son los pequeños y la etapa
`blackbox` de `run_addon.sh` usa `--tune`.

### Lo que no está verificado

- `--tune` con `GPBtree-FL` dentro de `run_blackbox.py` (el modo de humo lo desactiva); solo se comprobó que el
  modelo se construye con cada entrada de la rejilla.
- El tiempo de un ajuste de `GPBtree-FL` en los datos completos: 11 s en 2.000 grupos de Wages. Cronometrar uno en
  Vehicles antes de lanzar todo.
- Los dos diseños nuevos y `LQMM` en la simulación completa.
