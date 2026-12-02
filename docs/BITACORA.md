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

## 2026-11-30 — comprobación de v0.6 en la máquina de la corrida (i5-12450H)

Antes de lanzar `run_v06.sh` aquí:

- `pytest tests`: 31 de 31 pasan (incluidas las 12 nuevas de `test_family_one.py` y `test_family_kernel.py`).
- Humo de `run_blackbox_v06.py` en Wages (`--smoke --backbones T TQ N --kernel F Z --index t`) con **todas** las
  cajas negras, incluidas GPBoost y CatBoost, que no se habían corrido con los métodos nuevos: 141 s, ningún
  `FAILED`, los 25 métodos con pérdida finita. El de v0.5 tardaba 52 s.
- Humo de `run_real_v06.py` con las mismas opciones: 165 s, sin fallos.
- `aggregate_v06.py --ref FAMK` sobre esas salidas, sin simulación v0.6: escribe las tablas y el punto de control
  con el criterio 1b.

| Archivo | Qué faltaba | Qué se cambió |
|---|---|---|
| `correr_v06.sh` (nuevo) | `run_v06.sh` no guarda log ni tiempo por etapa, y una etapa con corridas `FAILED` termina con código 0 | Lanzador como `correr_todo.sh`: una etapa a la vez, log en `results/logs/v06_<etapa>.log`, segundos y número de líneas `FAILED` en `results/logs/v06_resumen.txt`, sin suspensión. `run_v06.sh` no se tocó |

`run_v06.sh` no incluye la simulación (`run_sim_v06.py`, nunca ejecutado), así que `results/tables_v06/sim.md`
saldrá vacío.

## 2026-11-30 — la corrida v0.6 se cortó por falta de memoria

`correr_v06.sh` con `WORKERS=8`: `real` terminó (45/45, 10 264 s). `blackbox` arrancó a las 03:08 y a las 07:20 el
kernel se quedó sin memoria: los 8 procesos de vehículos ocupaban entre 0.9 y 1.5 GB cada uno (14 GB en la
máquina). El kernel mató a VS Code y systemd cerró su grupo de procesos (`snap.code...scope: Failed with result
'oom-kill'`), que incluía la corrida, porque se había lanzado desde la terminal de VS Code. No quedó línea de fin en
`v06_resumen.txt` ni `FAILED` en el log.

Quedaron 30 de 45 corridas de `blackbox` (airbnb, auimport y rossmann completos; vehicles 3/9; wages 0/9). Se
perdieron las 6 de vehículos que estaban a medias (unos 75 minutos cada una). Para seguir: `WORKERS=5` y
`systemd-run --user --scope` para que la corrida tenga su propio grupo de procesos. No se cambió código.

## 2026-11-30 — relanzamiento de `blackbox` v0.6 y `results/` en git

- Relanzado a las 15:06 con `WORKERS=5 systemd-run --user --scope --unit=teb-v06-blackbox bash correr_v06.sh
  blackbox tables`. Faltaban 6 corridas de vehículos y 9 de Wages.
- A pedido de Tomás se desactivó la línea `/results/` de `.gitignore` para pasar los resultados a otro agente (que
  luego los quitará). `results/` ocupa 595 MB: 581 MB son los 171 `.npz` (ninguno pasa de 20 MB), que
  `aggregate.py` necesita para los intervalos y las comparaciones pareadas. Lo que entre en un commit queda en la
  historia de git aunque después se borre.

## 2026-11-30 — `results/` vuelve a `.gitignore`; CSV de tablas para el manuscrito

- Tomás pidió deshacer el cambio de `.gitignore`: `/results/` vuelve a estar ignorado. No se hizo ningún commit
  con resultados.
- `experiments/export_csv.py` (nuevo) junta en `docs/tablas_paper.csv` (formato largo) todas las tablas que pide
  `paper/main.tex` y `docs/tablas_paper_LEEME.md` describe cada una. Fuentes: `data/*.json`, `cells.json` de
  `aggregate_v06.py`, `results/sim/sim.jsonl` (la simulación es la de v0.5: `run_sim_v06.py` no se ha corrido) y
  los `.json` de cada corrida para los tiempos. Primera versión generada a las 15:13 desde `results/parcial_v06`,
  con `blackbox_v06` incompleto (30/45 corridas: faltan vehículos a τ = 0.95 y todo Wages).
- Lo que el `.tex` pide y el CSV no tiene: School, Labor y Orthodont (no están en la corrida); `lqmm`; los
  diagnósticos de `thm:scale` (κ(m⁺) y las cotas de la parte (b)); el cuantil predictivo posterior; el número de
  folds V como ablación; la cobertura del intervalo (q̂₀.₀₅, q̂₀.₉₅).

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

## 2026-11-30 — plan del 1 de diciembre: corridas 2–4 en esta máquina

- Se trajeron los 7 commits de `origin/main` (LQMM, `GPBtree-FL`, `run_addon.sh`, diseños `skew_effects` y
  `small_var`). Solo tocan `gpboost_trees`, que la corrida 1 en curso no usa. El conflicto en esta bitácora se
  resolvió dejando las entradas en orden de fecha. `pytest tests`: 40 de 40 pasan.
- La corrida 5 (TabPFN y TabICL, GPU) no se corre aquí.
- Humo de `run_sim_v06.py` (`skew_effects` y `small_var`, τ = 0.9, 1 réplica): sin fallos; **26 minutos por
  corrida** en un proceso con la máquina cargada. Con 30 réplicas serían 1 200 corridas, unas 65 h con 8
  procesos (el plan estimaba 26 h). Tomás decidió **10 réplicas por ahora** (400 corridas); se pueden completar
  después relanzando con `--reps 30`, porque las réplicas hechas se saltan.
- Simulación lanzada a las 17:24 con 6 procesos en la unidad `teb-sim06.scope` → `results/sim_v06/sim.jsonl`;
  log en `results/logs/sim06.log` y `sim06_resumen.txt`.

| Archivo | Qué faltaba | Qué se cambió |
|---|---|---|
| `correr_resto.sh` (nuevo) | Encadenar las corridas 2 y 3 tras la 1, y el paso `merge tables export` tras la simulación | Espera a `teb-v06-blackbox.scope`, corre `run_addon.sh real` y `blackbox`, espera a `teb-sim06.scope` y corre `merge tables export`, con log y tiempo por etapa en `results/logs/resto_*`. Lanzado a las 17:06 en la unidad `teb-resto.scope` con `WORKERS=5` |

| Archivo | Qué fallaba | Qué se cambió |
|---|---|---|
| `experiments/run_addon.py` | Importaba numpy antes de que `run_blackbox` fijara `OMP_NUM_THREADS=1` y compañía, así que cada proceso usaba todos los hilos del BLAS. Con la etapa `real` (5 procesos) y la simulación (6) a la vez, la carga llegó a 36–42 en 12 hilos y la simulación corría al 45% de un núcleo por proceso | Las variables de hilos se fijan antes de importar numpy, como en `run_real.py` y `run_sim.py`. Solo cambia el paralelismo, no los resultados. Corregido a las 18:20 del 30 de noviembre; los procesos de vehículos de la etapa `real` que ya corrían siguieron con el problema |

## 2026-11-30 — las corridas de LQMM con BLAS multihilo no se pueden fusionar

`merge_addon.py` (en una copia temporal, ya borrada) rechazó 36 de las 45 corridas de `run_addon.sh real`: los
grupos y episodios coinciden, pero los métodos de control (pooled, BLUP, OS, MODE_EB, EB) difieren de la corrida
principal entre 1e-5 y 5e-3 en términos relativos por episodio, y la tolerancia es 1e-8. Son las corridas de
airbnb, auimport, rossmann y vehicles, hechas antes del arreglo de hilos de `run_addon.py`; en las 9 de Wages,
hechas después, la diferencia es exactamente 0. No se cambió la tolerancia: las 36 corridas se apartaron a
`results/real_addon_multihilo/` y se relanzaron a las 19:01 con un hilo por proceso (`WORKERS=2`, unidad
`teb-lqmm-real.scope`, log `results/logs/resto_real_repeticion.log`). La etapa `blackbox` de `run_addon.sh`
arrancó a las 18:19, después del arreglo, así que no tiene este problema.

Resultado con lo que sí se fusionó (Wages, 15 celdas, protocolo cerrado): `LQMM` −8.5 % de pérdida relativa media,
`FAMK` −19.6 %, BLUP −7.2 %, TEB −13.0 %; `LQMM` es significativamente peor que `FAMK` en las 15 celdas.

### 2026-12-01 — run_addon.sh: el export ya no sobrescribe `docs/tablas_paper.csv`

- **Archivo:** `run_addon.sh`, etapa `export`.
- **Qué pasaba:** escribía `docs/tablas_paper.csv` (y su `_LEEME.md`) con `--ref FAM1_BB`, encima del CSV del 30 de noviembre (tablas v0.6, referencia FAMK, 19.123 filas).
- **Qué cambié:** la salida es ahora `docs/tablas_paper_plus.csv` (y `docs/tablas_paper_plus_LEEME.md`). La referencia sigue siendo FAM1_BB y nada más cambió. El archivo se reemplazó de forma atómica porque la etapa `blackbox` del mismo script estaba corriendo.
- **Resultado:** el CSV con FAMK se conserva y el de la corrida con LQMM y GPBtree-FL queda aparte.
- **LQMM en datos reales:** la repetición con un hilo pasó los controles en las 45 corridas. En la unión temporal, con FAMK como referencia, LQMM tiene −26.2 % de pérdida relativa media (FAMK −36.6 %, BLUP −24.8 %) y es significativamente peor que FAMK en las 72 celdas.

## 2026-12-01 — ablaciones y cobertura del intervalo añadidas al CSV

Tomás pidió añadir lo que faltaba de la lista de ablaciones: cuantil predictivo posterior, número de folds V, moda
con λ ajustado contra media con c ajustado, y la cobertura del intervalo (q̂ 0.05, q̂ 0.95). Esa lista salió de
`paper/main.tex` (la versión centrada en TEB); el manuscrito vigente es `paper_v07/`, cuyo método es HSS
(`FAM1_BB`). Las ablaciones se hicieron sobre los métodos en forma cerrada, como las plantea ese texto. Nada de
lo que ya existía cambió de definición.

| Archivo | Qué faltaba | Qué se añadió |
|---|---|---|
| `teb/predictive.py` (nuevo) | El cuantil predictivo posterior del modelo Laplace asimétrica × normal | `post_pred_quantile`: cuantil τ de la ley predictiva de un residuo nuevo (acción de Bayes para la pinball si la ALD fuera la ley verdadera), en forma cerrada por tramos y resuelto con Newton acotado; `select_c_ppq`: su temperatura con el criterio leave-one-out de TEB (un offset por clase de tamaño), evaluado en una submuestra de 20 000 filas leave-one-out porque cada cuantil es una búsqueda de raíz |
| `experiments/run_ablation.py` (nuevo) | Correr esas ablaciones sin repetir la corrida principal | Envuelve `run_real.py`. `--rules lite --ppq`: pooled, BLUP, OS, MODE_EB, MODE, EB, TEB más `PPQ_EB` (escalas EB) y `PPQ` (temperatura ajustada). `--V k`: los métodos de `teb.pipeline.fit_fold` sin los extras, con k folds de grupos |
| `experiments/ablation_tables.py` (nuevo) y `experiments/export_csv.py` | El CSV no tenía cobertura del intervalo ni diferencias pareadas entre moda y media | Tablas `interval_coverage`, `ablation_mode_mean`, `ablation_ppq` y `ablation_folds`; opciones `--ablation`, `--boot`, `--min-groups`; notas de las tablas nuevas en el `_LEEME.md` que genera |
| `actualizar_csv.sh` (nuevo) | Regenerar `docs/tablas_paper.csv` sin riesgo de perder filas | Exporta a `results/ablation/_csv` y solo reemplaza el archivo si todas las filas actuales siguen idénticas en el nuevo (salvo las dos tablas que dependen de corridas en curso) |
| `correr_ablaciones.sh` (nuevo) | Encadenar las tres corridas | Etapas `ppq`, `V2`, `V8` y al final `actualizar_csv.sh`; logs en `results/logs/ablacion_*` |
| `tests/test_predictive.py`, `tests/test_ablation_tables.py` (nuevos) | — | 6 pruebas: la función de distribución predictiva contra integración numérica (error < 1e-7), su densidad contra el cociente de verosimilitudes marginales de `teb.core.posterior`, el cuantil bajo el modelo simulado (cobertura 0.9495 con nominal 0.95 y pérdida no mayor que la media posterior con la mejor constante), la selección de temperatura, la igualdad del fold reducido con `fit_fold`, y la banda sobre puntajes conocidos |

Comprobaciones antes de lanzar (Wages, τ = 0.95, semilla 0):

- `--rules lite --ppq`, V = 4: los siete controles dan diferencia **0** con `results/real_v06` (pérdida, cobertura y
  cobertura cruda por grupo). 179 s.
- `--rules v05`, V = 4: los once métodos, incluidas `FAM_A`, `FAM_B` y `FAM`, dan diferencia **0** con la corrida
  principal, así que V = 4 no se repite: sale de `results/real_v06`. 195 s. Con V = 8: 401 s.
- La banda de `interval_coverage` coincide con `paper_v07/scripts/episodes.interval` (diferencia 5e-7, el redondeo
  del CSV).
- Entrenar la familia de una regla (`FAM1_*`) cuesta unos 150 s por fold y la de backbone de árboles otros 75 s; por
  eso la ablación de V **no** incluye `FAM1_BB` ni `FAMK`. Hacerla para HSS con backbone de árboles serían unas
  15–20 horas de núcleo más; queda sin correr hasta que Tomás lo decida.

`docs/tablas_paper.csv` se regeneró a las 06:46 con `actualizar_csv.sh`: las 19.123 filas anteriores siguen
idénticas y hay 3.176 nuevas (`interval_coverage` 2.852, `ablation_mode_mean` 324). Referencia FAMK, como estaba.

Corrida lanzada a las 06:44 en la unidad `teb-ablacion.scope` con `WORKERS=1` (el hilo que quedaba libre; la
simulación usa 6 y la caja negra 5): `ppq`, luego `V2`, luego `V8`, 45 corridas cada una. `pytest tests`: 46 de 46 pasan.

Resultados de las dos tablas que no necesitaban corrida (72 celdas con al menos 200 grupos, tres asignaciones):

- **Banda 0.05–0.95** (nominal 0.90; m = 1, 2, 3, 5; media de los 5 datasets). Con el offset por tamaño todos los
  métodos quedan entre 0.899 y 0.900. Sin offset: `FAMK` 0.900, `FAM1_BB` 0.901, TEB 0.861, CatBoost 0.853,
  Emb-MLP 0.807, LightGBM 0.726, GPB-FL 0.351 (0.190 con m = 1), GPB-TKC 0.332. Reducción del ancho medio frente
  al predictor agrupado, ya calibrados: `FAMK` 35.0 %, `FAM1_BB` 33.3 %, `FAM1` 30.8 %, `FAM` 30.1 %, TEB 29.5 %,
  2STEP 27.2 %, Emb-MLP 26.6 %, BLUP 26.0 %, GPB-FL 25.1 %, LightGBM 24.3 %, Emb-add 23.2 %, GPB-TKC 22.0 %,
  CatBoost 20.9 %. `FAMK` tiene la banda más estrecha en los cinco datasets.
- **Moda contra media.** `MODE` − `TEB` = +1.44 puntos de media (la moda es significativamente peor en 58 celdas y
  mejor en 7); en las escalas EB, `MODE_EB` − `EB` = +1.17 (peor en 57, mejor en 6). Por nivel, `MODE` − `TEB`:
  +1.71 (0.05), +0.89 (0.5), +1.73 (0.95). La temperatura aporta poco en este protocolo: `EB` − `TEB` = +0.15
  (TEB mejor en 37 celdas, EB mejor en 24; en Rossmann y AU imports gana EB) y `MODE_EB` − `MODE` = −0.12.

## 2026-12-01 — por qué la caja negra de GPBoost con árboles tarda días (diagnóstico, sin cambios de código)

No se cambió nada del código ni de la corrida; esto es solo lo que se midió a las 17:30–18:00.

**Síntoma.** En `results/logs/resto_blackbox.log` casi todos los ajustes de `GPBtree-FL` tardan 2–7 minutos (300
rondas) o 6–25 minutos (1000 rondas), pero algunos tardan horas con la misma configuración y los mismos datos:

- Airbnb, tau 0.5, asignación 2: once ajustes de 121–323 s y uno de 18.231 s.
- AU imports, tau 0.05, asignación 1: un ajuste de 24.603 s; los otros, de 800–2.738 s.
- AU imports, tau 0.5, asignación 1 (1000 rondas): seis ajustes de 336–440 s; el séptimo (fold 3, repetición 1)
  llevaba más de 14 horas a las 18:00.
- La selección de hiperparámetros (5 ajustes) tardó menos de 20 minutos en una tarea de AU imports, 11 horas en
  otra, y en dos más no había terminado tras 13 y 15 horas.

**Causa.** Se repitió ese séptimo ajuste fuera de la corrida (AU imports, tau 0.5, asignación 1, fold 3,
repetición 1, 1000 rondas, 99.418 filas, 4.998 grupos), con tiempo por ronda, la traza de GPBoost 1.8.0 y `gdb`:

- Rondas 2 a 293: 0,2–0,8 s cada una. Ronda 294: 346 s. La 295 iba igual cuando se detuvo.
- En la ronda 294, la reestimación de la varianza del efecto aleatorio (L-BFGS, que GPBoost repite en cada ronda de
  boosting) hizo 22 evaluaciones de la verosimilitud. En todas, la búsqueda de la moda de la aproximación de
  Laplace llegó al máximo de 1000 iteraciones sin converger, con unas 13 reducciones de paso por iteración
  (medido con `gdb`: 206 iteraciones y 2.680 evaluaciones en 13 s). La búsqueda de línea de L-BFGS también llegó
  a su máximo y los parámetros quedaron iguales (`cov_pars` 6,19271, escala 0,348356), así que la ronda siguiente
  empieza en el mismo punto y repite el costo.
- La pila en las muestras: `GBDT::Boosting` → `REModel::OptimCovPar` → `LBFGSSolver::minimize` →
  `FindModePostRandEffCalcMLLOnlyOneGroupedRECalculationsOnREScale` (`likelihoods_laplace.h`, línea 477 de v1.8.0).
  Los límites son `maxit_mode_newton_ = 1000` y `max_number_lr_shrinkage_steps_newton_ = 20`.
- No es un bucle infinito: cada ronda termina, pero cuesta unas 700 veces más. A 346 s por ronda, las 706 rondas
  que le faltaban a ese ajuste son unas 68 horas.

La documentación de GPBoost avisa de que con `asymmetric_laplace` la verosimilitud aproximada no es suave y la
búsqueda de línea de L-BFGS puede fallar (`max_num_restarts_lbfgs`).

**Lo que no es la causa.** La memoria (8 GB libres, sin intercambio activo) y los hilos (un hilo por proceso,
`OMP_NUM_THREADS=1`) están bien. La simulación va a ritmo constante desde el inicio (unos 3.000 s por corrida).

**Factores menores de la máquina.** El procesador (i5-12450H, 4 núcleos rápidos con dos hilos y 4 lentos) tiene 12
procesos a la vez y está a 95–96 °C con estrangulamiento térmico continuo (28,8 horas acumuladas en 6 días); los
núcleos rápidos van a 3,2–3,5 GHz de 4,4. El perfil de energía es `balanced`. Eso resta del orden de un 20 %, no
explica las horas.

**Consecuencias, sin decidir.** (1) Con la configuración actual la etapa no tiene una duración predecible: depende
de cuántos ajustes caigan en ese estado. (2) Los ajustes que caen en él siguen sumando árboles con una moda sin
converger, así que el número de `GPBtree-FL` en esas celdas viene de un optimizador que falló; conviene decirlo si
se reporta. (3) Cualquier remedio (otra variante de la verosimilitud, tope de iteraciones, no reestimar la
varianza en cada ronda, límite de tiempo por ajuste) cambia la configuración del competidor y obligaría a repetir
las 10 corridas ya hechas para que sean comparables: lo decide Tomás.

### 2026-12-01 18:02 — caja negra de GPBoost con árboles detenida (decisión de Tomás)

Se mataron `run_addon.sh blackbox` y sus procesos dentro de `teb-resto.scope`; el resto de la unidad sigue. En
`results/logs/resto_resumen.txt` la etapa figura como `FALLO (rc=143)`: es la parada manual, no un error.

- Quedan guardadas las 10 corridas terminadas de `results/blackbox_addon/` (Airbnb completo, 9, y AU imports
  tau 0.5 asignación 0). Al relanzar `run_addon.sh blackbox` se saltan.
- Se perdió lo que estaba a medias en AU imports (5 tareas, unas 15 horas cada una): el programa solo escribe al
  terminar una tarea entera, no guarda ajustes sueltos ni la selección de hiperparámetros.
- Sin correr: 8 tareas de AU imports y Rossmann, Vehicles y Wages completos (35 de 45).
- El paso final (`merge tables export`) sigue en cola tras la simulación; `merge_addon.py` deja como estaban las
  corridas sin complemento, así que `GPBtree-FL` y LQMM de la caja negra saldrán solo para esas 10.

### 2026-12-01 18:25 — prueba de remedios para el atasco de GPBoost (un solo ajuste; nada cambiado en el código)

Mismo ajuste que se atascaba (AU imports, tau 0.5, asignación 1, fold 3, repetición 1; 99.418 filas; 1.249 consultas),
un hilo, con la máquina cargada. Pérdida = pinball tras restar el cuantil tau de los errores, como en `bb.tune`.

| Variante | Rondas hechas | Tiempo | Rondas de más de 5 s | Pérdida |
|---|---|---|---|---|
| `asymmetric_laplace`, 300 rondas (configuración por defecto) | 300 | 1.029 s | 7 (de 35 a 227 s) | 0,43802 |
| `asymmetric_laplace`, 1000 rondas, cortando al atascarse | 294 | 425 s | 1 | 0,43809 |
| `asymmetric_laplace`, 1000 rondas (lo que corría) | — | unas 68 h estimadas | todas desde la 294 | sin medir |
| `asymmetric_laplace_ssn_alm`, 1000 rondas | 1000 | 963 s | 0 | 0,44135 |
| `asymmetric_laplace_admm_ssn_alm`, 1000 rondas | 1000 | 1.079 s | 0 | 0,44120 |

- El sufijo `_ssn_alm` es la opción que la documentación de GPBoost 1.8.0 da para este fallo (la marca como
  experimental): tras la búsqueda de la moda comprueba las condiciones de optimalidad exactas y, si no se cumplen,
  la refina. Con él ninguna ronda pasó de 3,6 s.
- "Cortando al atascarse" = detener el boosting cuando una ronda tarda más de 20 veces la mediana de las
  anteriores (y más de 10 s).
- La diferencia de pérdida (0,7 %) es de un solo ajuste y además compara 1000 rondas contra 300; no dice cuál
  variante predice mejor.
- Sin probar: otros datasets, tau 0.05 y 0.95, y la configuración con paso 0,05, que también se atascó.

Script y salidas en la carpeta temporal de la sesión (`prueba_gpb.py`, `prueba_*.log`); no están en el repositorio.

## 2026-12-01 19:00 — GPBoost con árboles: verosimilitud con `_ssn_alm` y seguro contra atascos (aprobado por Tomás)

Cambia la configuración del competidor `GPBtree-FL`. El nombre en las tablas sigue igual.

### Qué cambió

- **`teb/blackbox.py`, clase `GPBoostTrees`.** Fallaba así: con `likelihood="asymmetric_laplace"` algunos ajustes
  dejaban de converger y cada ronda pasaba de 0,5 s a minutos (diagnóstico de las 17:30, arriba). Cambios:
  - argumento nuevo `refine="ssn_alm"`: la verosimilitud pasa a ser `asymmetric_laplace_ssn_alm`. Con
    `refine=None` queda la de la primera corrida;
  - argumento nuevo `stall_factor=20.0` y función nueva `stalled`: el boosting se detiene en la primera ronda que
    tarde más de 20 veces la mediana de las anteriores y más de 10 s (nunca en las primeras 20). El modelo conserva
    las rondas hechas, `self.stall` dice dónde paró y se imprime una línea con `stalled`. `stall_factor=None` lo
    apaga. Depende del reloj: una corrida en la que se active no es exactamente repetible.
- **`experiments/run_blackbox.py`.** El JSON de cada corrida tiene una clave nueva, `stalls`: lista de los ajustes
  finales que el seguro detuvo (modelo, fold, repetición, ronda, segundos). Los de la selección de hiperparámetros
  solo quedan en el log.
- **`tests/test_addon.py`.** Test nuevo de la regla `stalled`. `pytest tests`: 47 de 47 pasan.

La rejilla de hiperparámetros, los episodios, las repeticiones y todo lo demás quedan como estaban.

### Validación (el ajuste de AU imports que se atascaba, ahora con la clase)

- Configuración nueva, 1000 rondas: 830 s, sin atasco, pérdida 0,441352 (idéntica a la de la prueba suelta).
- `refine=None`, 1000 rondas: el seguro paró en la ronda 294 (153 s contra 0,27 s de mediana), 324 s en total,
  pérdida 0,438094 (idéntica a la de la prueba suelta).
- Corrida de humo de punta a punta (`run_addon.py blackbox --smoke`, Wages): 114 s, `stalls` vacío.

### Resultados anteriores

Para que las 45 corridas tengan la misma configuración, las 10 hechas con la verosimilitud anterior se apartaron,
sin borrarlas: `results/blackbox_addon_original/` (20 archivos) y `results/logs/resto_blackbox_original.log`.
`results/blackbox_addon/` quedó vacía y se rehace entera.

### Cómo relanzar (lo hace Tomás)

```
systemctl --user stop teb-resto.scope; systemctl --user reset-failed teb-resto.scope 2>/dev/null
WORKERS=5 nohup systemd-run --user --scope --unit=teb-resto bash correr_resto.sh >> results/logs/resto_lanzamiento.log 2>&1 &
```

La unidad `teb-resto` que había solo esperaba a la simulación para correr el paso final; la nueva hace lo mismo
después de la caja negra.

### Pendiente de decir en el paper

GPBoost con árboles se corrió con el refinamiento `_ssn_alm` (que la librería marca como experimental) porque sin
él no terminaba; y cuántos ajustes detuvo el seguro, si alguno (`grep -c "stalled, boosting" results/logs/resto_blackbox.log`
y la clave `stalls`).

### 2026-12-02 — corrección: comparaciones de la caja negra dadas en el chat el 1 y 2 de diciembre

Las tablas de "% frente a pooled" que se le dieron a Tomás en el chat promediaban `ADJ_SIZE` (residuos ajustados), no
su pérdida pinball. Recalculadas con `check_loss(ADJ_SIZE, tau)` (coinciden con `by_m.loss_size` de los JSON). Con la
pérdida correcta, sobre Airbnb, AU imports y Rossmann completos: HSS (`FAM1_BB`) mejor que `GPBtree-FL` en 13 de 27
corridas; `GPBtree-FL` es el mejor en las tres celdas de Rossmann y en los extremos de Airbnb; FAMK, en AU imports y en
la mediana de Airbnb. GPBoost con `_ssn_alm` frente a la configuración anterior (10 corridas): casi igual en tau 0.05 y
0.5 (±1 punto), mejor en tau 0.95 de Airbnb (unos 3 puntos). No afecta a ningún archivo de resultados.

## 2026-12-02 16:00 — por qué GPBoost con árboles iguala o supera a HSS (análisis; nada cambiado en el código)

Sobre las 27 corridas completas (Airbnb, AU imports, Rossmann), pérdida pinball de `ADJ_SIZE`.

**1. Dónde gana de verdad.** Diferencia HSS − GPBtree-FL en % de la pérdida de `pooled`, error estándar por grupo:

| | tau 0.05 | tau 0.5 | tau 0.95 |
|---|---|---|---|
| Airbnb | +0,67 ± 0,82 | −2,21 ± 0,44 | +0,16 ± 0,74 |
| AU imports | +0,11 ± 0,08 | −1,31 ± 0,09 | −4,94 ± 0,33 |
| Rossmann | +2,73 ± 0,85 | +5,19 ± 0,35 | +0,53 ± 0,78 |

Positivo = gana GPBoost. En los extremos solo es significativo Rossmann 0.05; lo demás es empate o gana HSS.

**2. En Rossmann depende de m.** tau 0.95, % frente a `pooled`: m = 1: HSS −33,2, GPBtree −22,8; m = 2: −39,2 y
−34,8; m = 3: −41,0 y −44,0; m = 5: −46,8 y −52,3; m = 10: −47,9 y −57,0. Con tau 0.05 GPBoost gana en m = 2, 3, 5.

**3. La cabeza de GPBoost no está calibrada.** Cobertura cruda de GPBtree-FL en Rossmann, tau 0.95: 0,498 (m = 1),
0,667, 0,754, 0,820, 0,900 (m = 10); la de HSS está entre 0,946 y 0,958. Con tau 0.05: 0,418 con m = 1. Compite
solo después del ajuste por tamaño del protocolo.

**4. La ventaja de GPBoost en Rossmann está en la parte fija.** Experimento (asignación 0, fold 1; se entrena con
las filas de ajuste y se mide en las 120 filas de las 279 tiendas de prueba): pérdida pinball tras restar a cada
tienda su propio cuantil tau del residuo (lo que dejaría una cabeza de localización perfecta), en % frente a no
tener parte fija:

| Parte fija | tau 0.05 | tau 0.5 | tau 0.95 |
|---|---|---|---|
| Lineal agrupada | −23,1 | −32,8 | −28,5 |
| Árboles sin grupo, media (backbone T de HSS) | −30,1 | −37,7 | −32,8 |
| Árboles sin grupo, nivel tau (backbone TQ) | −30,7 | −38,5 | −28,3 |
| Árboles sobre la respuesta centrada por tienda | −38,3 | −46,8 | −44,4 |
| GPBoost con árboles (solo su parte fija) | −38,1 | −46,8 | −45,7 |

Los árboles sin grupo paran a las 70 rondas (parada temprana sobre tiendas apartadas, donde domina la diferencia
entre tiendas: sd entre tiendas 0,321, dentro 0,277); centrados por tienda llegan a 327. Es decir, el backbone sin
grupo de HSS deja sin explicar variación dentro de la tienda que GPBoost sí aprende, porque ajusta los árboles
junto con el efecto de tienda.

**5. Selección de backbone.** Los criterios de entrenamiento quedan casi empatados y en los extremos HSS elige
casi siempre un backbone lineal (Airbnb 0.05: A en 12 de 12 folds, aunque `FAM1_TQ` da −15,3 frente a −14,3).

Límites: el punto 4 es un fold de un dataset, y el suelo usa las 120 filas de cada tienda. Faltan Vehicles y Wages.
Sin probar: HSS con un backbone de árboles entrenado sobre la respuesta centrada por grupo (sería un cambio del
método; lo decide Tomás).
