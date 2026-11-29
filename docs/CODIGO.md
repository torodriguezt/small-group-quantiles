# TEB v0.5: código para las semanas 1–3 de la hoja de ruta

Código completo para fijar el método, correr todas las simulaciones y los experimentos con datos reales (con los baselines que pedirá un revisor) y evaluar el punto de control del 20 de diciembre. La hoja de ruta está en [HOJA_DE_RUTA.md](HOJA_DE_RUTA.md).

## Estado: nada de esto se ha ejecutado

Lo escribí sin correrlo, como pediste. Solo comprobé que los 25 archivos Python tienen sintaxis válida, que los nombres que se importan entre módulos existen, y la sintaxis del script de shell. Conviene distinguir tres niveles de riesgo:

| Parte | De dónde sale | Riesgo |
|---|---|---|
| `teb/core.py`, `baselines.py`, `crossfit.py` | Copia sin cambios de v0.4 (verificado contra cuadratura) | Bajo |
| Familia entrenada (rama posterior), episodios, arnés m-shot, arnés de simulación, preparación de vehículos / Rossmann / Inside Airbnb, curvas one-shot, comprobaciones del teorema | Reescritura de los prototipos que sí corrí el 29 de noviembre (`prototypes/codigo/`) | Medio: misma lógica, interfaz nueva |
| Rama lineal exacta de la familia, perfil en `b`, baselines tipo Aurora (lineal y k vecinos), `teb/blackbox.py` y `run_blackbox.py`, presets `wages` / `airbnb_bench` / `auimport` / `wine` / `flights` / `generic`, `aggregate.py`, `figures.py`, tests | Nuevo | Alto: espera errores en la primera corrida |

Por eso el primer paso es `bash run_all.sh tests smoke`, que tarda pocos minutos y ejercita todo de punta a punta en pequeño.

## Estructura

```
teb/                 el paquete
  core, baselines, crossfit, diagnostics   v0.4 (posterior exacto, ajuste EB, LOO cerrado, modelo mixto, QR)
  family.py          la media posterior como familia de reglas; entrenamiento por pinball leave-one-out
  pipeline.py        todo lo que se ajusta en los otros folds y el resumen de grupo de cada método
  episodes.py        folds de grupos y episodios leave-one-out
  mshot.py           arneses de evaluación: m-shot (datos reales) y split fijo (simulación)
  blackbox.py        GPBoost, LightGBM, CatBoost y redes con embeddings
  datasets.py        preparación de los datos reales
  stats.py           pinball, offsets conformales, bootstrap por grupos
experiments/
  designs.py         diseños de simulación (los 4 de v0.4 y 3 nuevos)
  run_sim.py         simulación completa
  prep_data.py       convierte cada dataset a .npz
  run_real.py        m-shot con todos los métodos en forma cerrada, 3 niveles y 3 semillas
  run_blackbox.py    m-shot con los competidores de caja negra, pareado con los de forma cerrada
  oneshot_curve.py   el "palo de hockey" (R5 de la hoja de ruta)
  theory_checks.py   comprobaciones numéricas del teorema de los dos extremos y del lema de rango
  aggregate.py       tablas y veredicto del punto de control
  figures.py         figuras
tests/               pytest
run_all.sh           todas las etapas en orden
```

## Instalación

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`numpy`, `scipy` y `pandas` son obligatorios. `gpboost`, `lightgbm`, `catboost` y `torch` son opcionales: el modelo cuyo paquete falte se omite con un aviso. La versión de GPBoost debe incluir la verosimilitud `asymmetric_laplace`.

## Orden recomendado

```
bash run_all.sh tests          # 1. pytest (alrededor de un minuto)
bash run_all.sh prep           # 2. prepara los datasets que encuentre
bash run_all.sh smoke          # 3. corrida mínima de simulación, datos reales, caja negra y tablas
WORKERS=32 bash run_all.sh sim real blackbox oneshot theory tables     # 4. todo
```

Todas las etapas se pueden relanzar: lo que ya terminó se salta. `run_all.sh` sin argumentos ejecuta todo en orden.

Variables de entorno: `PY` (intérprete), `WORKERS`, `SEEDS` ("0 1 2"), `TAUS` ("0.05 0.5 0.95"), `SIM_TAUS` ("0.1 0.5 0.9 0.95"), `SIM_REPS` (10), `BB_REPS` (3), `BB_MODELS`, y la ruta de cada archivo de datos (abajo).

## Datos

| Nombre | Variable y ruta por defecto | Origen |
|---|---|---|
| vehicles | `VEHICLES=raw/vehicles.csv` | No está en el repositorio (1.1 GB); ver `raw/README.md` |
| rossmann | `ROSSMANN=raw/rossmann-store-sales` | No está en el repositorio; ver `raw/README.md` |
| airbnb | `AIRBNB=raw/airbnb.csv.gz` | Carpeta `data/` de github.com/fabsig/Compare_ML_HighCardinality_Categorical_Variables |
| wages | `WAGES=raw/wages.csv.gz` | Mismo repositorio |
| auimport | `AUIMPORT=raw/au_anual_import_commodity.csv.gz` | Mismo repositorio |
| wine | `WINE=raw/winemag-data-130k-v2.csv` | Kaggle, "Wine Reviews" |
| flights | `FLIGHTS=raw/flights.csv` | En R: `write.csv(nycflights13::flights, "flights.csv", row.names = FALSE)` |
| airbnb_inside | `AIRBNB_INSIDE=raw/listings.csv.gz` | insideairbnb.com (opcional; es el proxy que usé) |

Cualquier otro CSV entra con el preset genérico:

```
python experiments/prep_data.py generic --src archivo.csv --target y --group id --out data/nombre.npz [--log-target] [--drop col1 col2]
```

`prep_data.py` imprime filas, grupos y proporción de grupos pequeños. Compáralos con tu Tabla 1 (Airbnb 49 976 filas y 39 393 anfitriones; Wages 28 013 y 4 696; AUimport 125 602 y 4 999): si no coinciden, la columna de respuesta o de grupo no es la que usa el paper.

Los tres archivos del repositorio ya están en `raw/` (los bajé el 29 de noviembre). Comprobé con ellos los nombres de columna, el número de filas y de grupos (coinciden con tu Tabla 1) y la escala de la respuesta:
- en `airbnb.csv.gz`, `price` **ya es el logaritmo del precio** (mínimo 2.30, mediana 4.66), así que el preset no lo transforma;
- en `wages.csv.gz`, `ln_wage` ya es logaritmo;
- en el de importaciones, `trade_usd` está en dólares (de 1 a 2.2·10¹⁰) y el preset toma el logaritmo.

Los cargadores en sí siguen sin ejecutarse. El repositorio acompaña a Sigrist (2023), "A Comparison of Machine Learning Methods for Data with High-Cardinality Categorical Variables" (arXiv:2307.02071): esa es la cita del benchmark. El origen de los datos de Airbnb, según el README del repositorio, es github.com/PouyaREZ/AirBnbPricePrediction (Rezazadeh, Nikolenko y Rezaei).

## Qué hace cada etapa

**`sim`** — `experiments/run_sim.py`. Siete diseños (normal, skewed_het, group_scale, t3, informative, informative_strong, locscale), cuatro niveles y 10 réplicas: 280 corridas con G = 2000 grupos. Protocolo de v0.4: folds de grupos, un offset conformal por tamaño de entrenamiento. Salida: `results/sim/sim.jsonl`, una línea por corrida, con el exceso de pinball (×100) y la cobertura por tamaño de cada método.

**`real`** — `experiments/run_real.py`. Tarea m-shot (m = 1, 2, 3, 5, 10) para cada dataset, tres niveles y tres asignaciones de folds. Salida en `results/real/`: un `.json` y un `.npz` por (nivel, semilla).

**`blackbox`** — `experiments/run_blackbox.py`. Cada modelo se reajusta con los folds de ajuste más las filas de soporte de los grupos de prueba y predice las consultas. Reporta la predicción cruda, con un offset global y con offsets por tamaño. Incluye en los mismos episodios a pooled, BLUP, dos pasos, TEB y la familia, para que la comparación sea pareada. Con `--tune` elige los ajustes de árboles y redes en una tarea interna.

**`oneshot`** y **`theory`** — el palo de hockey por dataset y las comprobaciones del teorema.

**`tables`** — `experiments/aggregate.py` escribe en `results/tables/`:
- `real_main.md`: pérdida relativa al predictor agrupado, por dataset, nivel y tamaño;
- `real_summary.md`: resumen por método, cobertura de la familia y cobertura de las predicciones crudas frente a k/(m+1);
- `blackbox.md`: los competidores de caja negra contra la familia;
- `sim.md`: la simulación;
- `checkpoint.md`: los tres criterios y el veredicto.

## Métodos (nombres en las tablas)

| Nombre | Qué es |
|---|---|
| `pooled` | Regresión cuantílica agrupada, sin información del grupo |
| `OS` | Estadístico de orden del soporte (la moda "bloqueada") |
| `MODE_EB`, `MODE` | Moda posterior exacta en las escalas EB y con temperatura por leave-one-out |
| `EB`, `TEB` | Media posterior exacta en las escalas EB y con una temperatura (método de v0.4) |
| `BLUP` | Modelo mixto gaussiano |
| `2STEP` | Regresión cuantílica de y sobre [x, media encogida leave-one-out del grupo] |
| `FAM_A`, `FAM_B` | Familia entrenada con residuos del ajuste EB al nivel τ, y con soporte en residuos del modelo mixto |
| `FAM` | Por clase de tamaño, `FAM_A` o `FAM_B` según la pérdida leave-one-out en los otros folds. **Es el método propuesto** |
| `AURORA` | Regresión cuantílica lineal sobre los estadísticos de orden del soporte (Aurora de Ignatiadis et al. con pinball) |
| `AURORA_KNN` | La versión no paramétrica: cuantil de las filas retenidas de los k soportes más cercanos |
| `STACK` | Regresión cuantílica sobre [media encogida, media TEB, L-escala] |
| `GPB-FL`, `GPB-TKC` | GPBoost lineal con Fisher–Laplace y con TKC |
| `LightGBM`, `CatBoost` | Árboles con objetivo cuantílico y el grupo como categórica |
| `Emb-add`, `Emb-MLP` | Embedding escalar aditivo (el modelo de la Prop 3.4) y red con embedding de dimensión 8 |

## Punto de control

`checkpoint.md` evalúa, sobre las celdas (dataset, nivel, tamaño) con al menos 200 grupos:

1. `FAM` a menos de 1 punto del mejor método en al menos el 85% de las celdas;
2. `FAM` gana por 2 puntos o más al mejor entre BLUP, dos pasos y GPBoost con offsets por tamaño en al menos el 40%;
3. cobertura por tamaño: 90% de las celdas a ±0.01 del nivel y ninguna a más de 0.02;
4. al menos 5 datasets.

El criterio 3 es algo más laxo que el "±0.01" literal de la hoja de ruta, porque con 200–400 grupos el error de muestreo de la cobertura ya ronda 0.005–0.01. El archivo imprime también la desviación máxima para que juzgues con el criterio literal. Si no hay resultados de GPBoost, lo dice y el criterio 2 queda sin evaluar del todo.

## Tiempos (estimaciones, no mediciones de este código)

- Simulación: una corrida de los prototipos tardaba 2–3 minutos en un núcleo cargado; con los dos canales calculo 3–5. Las 280 corridas serían unas 15–25 horas de núcleo.
- Datos reales: vehículos tardó unos 10 minutos por (nivel, semilla); los otros que probé, de 1 a 4.
- Caja negra: no lo sé. Son `V × BB_REPS` reajustes de cada modelo por (nivel, semilla), más la búsqueda de ajustes si se usa `--tune`.

## Qué revisar en la primera corrida

1. **GPBoost devuelve el cuantil.** En `blackbox.md`, la cobertura cruda de `GPB-*` con m = 10 debe acercarse a τ. Si queda cerca de 0.5 en todos los niveles, `predict` está devolviendo otra cosa y hay que cambiar `predict_response` en `teb/blackbox.py`.
2. **LightGBM usa el grupo.** Si su pérdida coincide con la de `pooled` para soportes pequeños, la librería está fusionando las categorías raras; revisa `max_bin` y `min_data_per_group` en `LightGBMQuantile`.
3. **La variante `gpboost_trees`** está escrita de memoria y viene desactivada.
4. **Convergencia del ajuste EB**: `eb_converged` en los `.json` de `results/real`.
5. **Elección de canal**: `pick` en los mismos `.json` dice qué canal eligió cada clase de tamaño.

## Lo que no está incluido

- Grupos no vistos (m = 0) en datos reales.
- El split estático del paper (un tercio de las filas de cada grupo a prueba) sobre datos reales; aquí la evaluación real es solo m-shot.
- Parte fija aprendida (árboles) para los métodos en forma cerrada.
- `lqmm`.
- Ajuste fino de GPBoost y validación cruzada anidada para los modelos de caja negra.
