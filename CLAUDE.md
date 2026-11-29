# Contexto para el agente

Este repositorio es el trabajo de Tomás para un paper de ICML 2027 sobre predicción de cuantiles con muchos grupos
pequeños. Tu tarea en esta máquina es **ejecutar** el código de las semanas 1–3 de la hoja de ruta, arreglar lo que
falle y entregar las tablas del punto de control. Escríbele a Tomás en español.

## Lee esto primero, en este orden

1. [docs/HOJA_DE_RUTA.md](docs/HOJA_DE_RUTA.md): qué se encontró, qué falta, plan por semanas, criterios del punto
   de control del 20 de diciembre de 2026.
2. [docs/CODIGO.md](docs/CODIGO.md): qué hace cada etapa, nombres de los métodos, riesgo de cada módulo y qué
   revisar en la primera corrida.
3. [docs/memory/](docs/memory/): las notas del agente que escribió el código (estado del proyecto, referencias,
   cómo quiere Tomás las revisiones).
4. [docs/teorema_dos_extremos.tex](docs/teorema_dos_extremos.tex) y [paper/main.tex](paper/main.tex) cuando el
   código cite un lema o una ecuación ("Lemma A.11 of v0.4" es del manuscrito en `paper/`).

## Lo que tienes que saber antes de correr nada

- **El código de la raíz (`teb/`, `experiments/`, `tests/`) nunca se ha ejecutado.** Se escribió el 29 de noviembre
  de 2026 y solo se comprobó la sintaxis. Espera errores en la primera corrida, sobre todo en `teb/blackbox.py`,
  `experiments/aggregate.py`, los presets de `teb/datasets.py` que no son vehículos ni Rossmann, y los tests.
- `prototypes/` sí se ejecutó: de ahí salen todos los números de la hoja de ruta. Si un resultado nuevo contradice
  uno de la hoja de ruta, compara primero contra el prototipo correspondiente (`docs/CODIGO.md` dice cuál es).
- Los resultados previos son de prototipo: una sola asignación de folds en datos reales y 2 réplicas de simulación.

## Orden de trabajo

```
bash run_all.sh tests
bash run_all.sh prep
bash run_all.sh smoke
WORKERS=<núcleos> bash run_all.sh sim real blackbox oneshot theory tables
```

Cronometra una tarea de caja negra en `smoke` antes de lanzar todo: esa etapa domina el costo (estimado, no
medido: 50–120 horas de núcleo) y GPBoost es la incógnita.

## Datos

En `raw/` están Airbnb, Wages y AU imports. Faltan `raw/vehicles.csv` y `raw/rossmann-store-sales/`, que no están
en el repositorio ([raw/README.md](raw/README.md)); el punto de control pide al menos 5 datasets. Tras `prep`,
compara filas y grupos con los de `raw/README.md`. En `airbnb.csv.gz`, `price` ya es logaritmo.

## Reglas

- Si arreglas un error, cambia lo mínimo y anótalo en `docs/BITACORA.md` (créalo): archivo, qué fallaba, qué
  cambiaste. Tomás necesita saber qué difiere de lo que se escribió.
- No cambies la definición de un método ni de un criterio del punto de control para que un resultado mejore. Si
  algo parece mal definido, déjalo anotado y sigue.
- Reporta los resultados tal como salen, también si `FAM` pierde contra `AURORA_KNN`, GPBoost o los árboles: esa
  comparación decide a qué conferencia va el paper.
- No subas a git `data/`, `results/` ni los archivos crudos que faltan (ya están en `.gitignore`).

## Qué entregar

`results/tables/` completo (`real_main.md`, `real_summary.md`, `blackbox.md`, `sim.md`, `checkpoint.md`), las
figuras, `docs/BITACORA.md`, los tiempos reales de cada etapa y la lista de modelos que se omitieron por falta de
librería o por error.
