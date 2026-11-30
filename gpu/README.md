# GPU: modelos fundacionales tabulares (TabPFN-3.5 y TabICLv2)

Esta carpeta corre los dos modelos sobre **los mismos episodios** que `experiments/run_blackbox.py`: mismos folds,
mismas filas, mismos soportes, mismas consultas y mismas mitades de calibración para cada semilla. Así sus
resultados quedan pareados con los de GPBoost, LightGBM, la red con embedding y HSS (comprobado con la semilla 0
en Wages y Rossmann: los episodios coinciden uno a uno).

Cada modelo se ajusta **una vez** por (semilla, fold, repetición) y devuelve los tres niveles (0,05, 0,5, 0,95) a la
vez: 180 ajustes por modelo para la corrida completa.

| Archivo | Qué hace |
|---|---|
| `fm_models.py` | Envoltorios de TabPFN-3.5 y TabICLv2 (y `Dummy`, solo para probar en el portátil) |
| `run_fm.py` | Corrida; escribe `results/fm/<dataset>_tau<nivel>_seed<semilla>.{npz,json}` en el formato de `run_blackbox.py` |
| `smoke_test.py` | Prueba de cinco minutos: instalación, pesos, llamadas, tiempo y memoria de un ajuste |
| `run_gpu.sh` | La corrida completa, del dataset más chico al más grande |
| `requirements.txt` | Lo que hay que instalar en la máquina con GPU |

## Pasos en la máquina alquilada

1. Python 3.10 o más nuevo (TabPFN lo exige) y PyTorch con CUDA (las imágenes de PyTorch de Vast.ai ya lo traen).
2. Copiar el repositorio y **solo** `data/{airbnb,wages,auimport,vehicles,rossmann}.npz`. No copiar los datasets
   reservados (imdb, news, spotify).
3. `pip install -r requirements.txt` y, desde la raíz del repositorio, `pip install -r requirements.txt` si faltan
   numpy o scipy.
4. **Licencia de TabPFN**: los pesos de TabPFN-3.5 piden aceptar la licencia (no comercial; permite investigación y
   publicar resultados). En una máquina sin navegador: aceptarla en ux.priorlabs.ai, pestaña License, y exportar
   `TABPFN_TOKEN=<token>`. TabICLv2 descarga sus pesos de Hugging Face sin token.
5. Prueba: `python gpu/smoke_test.py --data data/wages.npz` y luego `--data data/vehicles.npz` (el contexto más
   grande, unas 130.000 filas). Anotar el tiempo por ajuste y la memoria máxima. Si algo falla, parar aquí.
6. Corrida completa: `bash gpu/run_gpu.sh` (se puede relanzar: salta lo que ya terminó).
7. Copiar `results/fm/` y `results/fm_log.txt` de vuelta, **borrar los datos** de la máquina y destruirla.

## Qué falta verificar al instalar (no pudimos confirmarlo en la documentación)

- Si `TabPFNRegressor` acepta `random_state` (el envoltorio lo intenta y, si no, sigue sin él).
- La firma exacta de `TabICLRegressor.predict` con `alphas` (está en su tutorial, no en la referencia).
- Cómo trata cada modelo la columna de categoría con hasta 39.000 niveles. Se pasa como columna categórica de
  pandas; TabPFN dice respetarla cualquiera sea su número de valores, TabICL la codifica como ordinal.

## Después

`results/fm/` tiene el mismo formato que `results/blackbox_v06/`; falta sumarlo a la agregación
(`experiments/aggregate_v06.py`) para que TabPFN y TabICL entren en la Tabla 2. Se hace cuando vuelvan los resultados.
