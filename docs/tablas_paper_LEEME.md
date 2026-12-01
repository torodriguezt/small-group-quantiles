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
| `timing` | Computing times: mean seconds per run (dataset, level, seed) and per model fit | 40 |
| `checkpoint` | Checkpoint of 20 December: the criteria and the verdict | 9 |
