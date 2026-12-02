# Tablas para el manuscrito

`tablas_paper.csv` reúne en formato largo todas las tablas que pide `paper/main.tex` (sección 5 y apéndice "Experiments to regenerate"). Se genera con `experiments/export_csv.py`.

Método de referencia: `FAMK`. Columnas: `table`, `dataset`, `design`, `tau`, `m`, `method`, `metric`, `value`, `lo`, `hi`, `n`, `note`.

| `table` | Qué es | Filas |
|---|---|---|
| `datasets` | tab:datasets. Real datasets: rows, groups, median group size, share of singletons, covariates | 55 |
| `real_loss` | Real data, closed-form methods: pinball loss relative to the pooled predictor (%), size offsets, mean over fold assignments, 95% bootstrap interval over groups | 2364 |
| `real_loss_dataset` | Real data, closed-form methods: mean relative loss per dataset (%), cells with >= 200 groups | 164 |
| `bb_loss` | Black-box competitors and our methods on the same episodes: relative loss (%) with size offsets (metric loss_size) and with one global offset (metric loss_global) | 3294 |
| `bb_vs_ref` | Black-box table: loss of the method minus loss of the reference method (points), 95% bootstrap interval; positive = the reference is better | 1578 |
| `bb_loss_dataset` | Black-box table: mean relative loss per dataset (%), size offsets, cells with >= 200 groups | 119 |
| `coverage_size` | RQ2. Coverage after the size offset, by dataset, level and support size | 4083 |
| `coverage_error` | RQ2. Coverage error by size, sum_m w_m |cov_m - tau| (w_m = share of episodes), and worst size | 1014 |
| `raw_coverage` | RQ1 (fig:coverage, cor:kn1). Coverage of the raw predictions (no offset) and the law k/(m+1) | 4155 |
| `ablation` | RQ4. Our method and its variants and components, relative loss (%), cells with >= 200 groups | 92 |
| `sim_excess` | Simulation: excess pinball loss x100 by design, level and method (mean and s.e. over replicates) | 308 |
| `sim_coverage` | Simulation: coverage by group size (mean over replicates) | 1848 |
| `interval_coverage` | Band between the calibrated quantiles 0.05 and 0.95 on the episodes of the black-box table: share of the queries inside (nominal 0.90) with size offsets (inside_band_size, 95% bootstrap interval over groups), one global offset (inside_band_global) and no offset (inside_band_raw), and reduction of its mean width over the pooled predictor (%) | 2852 |
| `ablation_mode_mean` | RQ4. Posterior mode against posterior mean, paired by group: MODE - TEB (tuned shrinkage and offset against tuned temperature and offset), MODE_EB - EB (empirical Bayes scales), EB - TEB and MODE_EB - MODE (what the temperature adds); points of relative loss, positive = the second is better | 324 |
| `ablation_ppq` | RQ4. Posterior predictive quantile (PPQ_EB at the empirical Bayes scales, PPQ with a tuned temperature) against the posterior mean and mode on the episodes of the main run: relative loss (%), coverage, raw coverage, paired differences and chosen temperatures | 2307 |
| `ablation_folds` | RQ4. Number of folds V (column design): relative loss (%) and coverage of the closed-form methods with V = 2 and V = 8 against the main run (V = 4), and differences paired by group | 6300 |
| `timing` | Computing times: mean seconds per run (dataset, level, seed) and per model fit | 40 |
| `checkpoint` | Checkpoint of 20 December: the criteria and the verdict | 9 |

## Tablas añadidas el 1 de diciembre de 2026

Las calcula `experiments/ablation_tables.py`. Una celda es (dataset, nivel, tamaño de soporte); las diferencias están
en puntos de pérdida relativa al predictor agrupado y van pareadas por grupo, con intervalo bootstrap del 95 % sobre
grupos; los resúmenes (`m = all`) promedian las celdas con al menos 200 grupos y su `note` cuenta en cuántas la
diferencia es significativa.

- `interval_coverage`: banda entre los cuantiles calibrados 0.05 y 0.95 de cada episodio de la tabla de cajas
  negras (los episodios no dependen del nivel, así que la banda se conoce episodio a episodio). `inside_band_size`
  es la fracción de respuestas dentro de la banda con el offset por tamaño (nominal 0.90), `inside_band_global` con
  un solo offset e `inside_band_raw` sin offset; `band_width_reduction_pct` es cuánto más estrecha es la banda que la
  del predictor agrupado. `m = all` reúne m = 1, 2, 3 y 5, como `tab_diagnostics` del manuscrito (misma definición
  que `paper_v07/scripts/episodes.py`). En `BLUP` la predicción cruda es la misma en los dos niveles y su banda
  cruda tiene ancho cero.
- `ablation_mode_mean`: moda posterior contra media posterior en las corridas en forma cerrada. `MODE` es la moda
  exacta con su encogimiento (lambda = c sigma / s2) y su offset ajustados por el criterio leave-one-out; `TEB`, la
  media exacta con c y offset ajustados; `MODE_EB` y `EB`, las mismas en las escalas de Bayes empírico. Un valor
  positivo en `loss_minus_X_pts` dice que X tiene menos pérdida.
- `ablation_ppq`: cuantil predictivo posterior, la acción de Bayes para la pérdida pinball si la Laplace asimétrica
  fuera la ley verdadera del error (`teb/predictive.py`). `PPQ_EB` usa las escalas de Bayes empírico; `PPQ`, una
  temperatura elegida con el criterio leave-one-out de TEB, evaluado en una submuestra de 20 000 filas. Sale de
  `experiments/run_ablation.py --rules lite --ppq` sobre los mismos episodios de la corrida principal: los
  controles (pooled, BLUP, OS, MODE_EB, MODE, EB, TEB) deben coincidir con ella a 1e-8 o la corrida se descarta.
  `temperature_c` es la temperatura elegida (media geométrica sobre folds y asignaciones).
- `ablation_folds`: número de folds de grupos V (columna `design`). V = 4 es la corrida principal; V = 2 y V = 8
  salen de `experiments/run_ablation.py --V`. Con otro V cambian los folds y, con ellos, los episodios de cada
  grupo, así que `rel_loss_minus_V4_pts` se parea por grupo sobre los grupos evaluados con ambos V. Métodos: los de
  forma cerrada sobre backbones lineales (BLUP, 2STEP, OS, MODE_EB, MODE, EB, TEB, FAM_A, FAM_B y FAM, la familia
  con una regla por clase de tamaño). No incluye la familia sobre backbones de árboles ni los pesos de kernel.
