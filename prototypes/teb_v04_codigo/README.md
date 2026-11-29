# TEB v0.4: método único y baselines nuevos

Implementación independiente en Python (numpy y scipy). Verificada contra cuadratura, diferencias
finitas y el código de la auditoría (`tests/test_core.py`).

## Módulos
- `teb/core.py`
  - Posterior exacto (Prop. 3.1), ajuste EB exacto con gradiente analítico (Lema A.3(i)) y LOO en forma cerrada.
  - `select_c_delta`: **TEB := (c, δ) por LOO**. Con `stat="mode"` hace lo mismo para la moda: es el embedding aditivo con weight decay y offset tuneados por LOO ("mode-LOO").
  - Offsets por tamaño de grupo (`binned_quantiles`).
  - `cstar_information_matching`: c* = τ(1−τ)/(σ̂ f̂), con f̂ por Hall–Sheather sobre residuos centrados en la mediana del grupo.
  - `safebayes_c`: R-SafeBayes con la pérdida check esperada bajo el posterior, en forma cerrada.
- `teb/baselines.py`
  - QR lineal (programación lineal, HiGHS).
  - LMM gaussiano por máxima verosimilitud perfilada, con cuantil predictivo y BLUP.
  - Two-step "encoded".
  - Shifts por CV, global y **Mondrian por tamaño** (`cv_shift_tables`, `apply_mondrian`).
- `bench_sim.py`: diseño de la Sec. 4.1 con todos los métodos. `aggregate_sim.py` resume los resultados.
- `bench_meanstage.py`: TEB con etapa de media elegida por el propio LOO (TEB-sel).
- `best_competitor.py`: la cifra del abstract (TEB frente al mejor competidor por celda) a partir de un CSV largo con columnas `dataset, tau, split, method, loss`.

## Cómo enchufarlo a tus datos reales
```python
from teb import Groups, fit_eb, select_c_delta, group_stat, cv_shift_tables, apply_mondrian
g   = Groups(gid, train_rows)                        # gid: id de grupo por fila
eb  = fit_eb(y, X, g, tau)                           # X: diseño lineal (+ columna del learner cross-fitted)
r   = y - X @ eb["beta"]
sel = select_c_delta(r, g, tau, eb["sigma"], eb["s2"])            # TEB
M   = group_stat(r, g, tau, sel["c"] * eb["sigma"], eb["s2"])     # dict gid -> media posterior
pred = X_test @ eb["beta"] + sel["delta"] + [M.get(k, 0.0) for k in gid_test]
# Mondrian para cualquier competidor: fit_predict(fit_rows, pred_rows) -> predicciones
tab = cv_shift_tables(fit_predict, y, gid, train_rows, tau)
pred_comp = apply_mondrian(pred_comp_raw, test_sizes, tab)       # test_sizes = filas de entrenamiento del grupo
```
Las clases de tamaño son 1, 2, 3, 4–7 y 8+. Una clase con menos de 50 residuos se fusiona con la anterior.

## Añadido el 29-11-2026: TEB tal como lo define v0.4 y diagnósticos
- `teb/crossfit.py`: **el TEB de v0.4** (Sección 4 y Algoritmo 1 de `main.tex`).
  - Cross-fitting por grupos en V folds.
  - `c` elegido con el criterio (2): un offset por clase de tamaño, en vez de un δ global.
  - Offsets por tamaño calibrados en el fold retenido: un score submuestreado por grupo y el rango conformal ⌈τ(G+1)⌉.
  - Tiene garantía de cobertura dado el tamaño en muestra finita (Thm 4.3).
  - `variant=("subsample", "exact")` calcula las dos variantes con los mismos ajustes.
- `teb/diagnostics.py`:
  - `scale_bounds`: Thm 3.6(a)–(b) en tu ajuste EB (κ(0), κ(m⁺), κ(r_max) y sus cotas).
  - `informative_size`: ¿depende la ley de un grupo de su tamaño? (Assumption 4.2(ii)).

```python
from teb.crossfit import teb_crossfit
from teb.diagnostics import scale_bounds, informative_size
cf = teb_crossfit(y, X, gid, train_rows, test_rows, tau, V=5, variant=("subsample", "exact"), min_cal=100)
q = cf["by_variant"]["subsample"]["q_auto"]       # predicción práctica (offset exacto si >= min_cal grupos)
eb = fit_eb(y, X, Groups(gid, train_rows), tau)
print(scale_bounds(y - X @ eb["beta"], gid, train_rows, tau, eb["sigma"], eb["s2"]))
```

**Ojo:** `select_c_delta` y `TEB+size-delta` de `bench_sim.py` son el TEB-c de v0.3. Son in-sample, con δ global o por bins, y no tienen la garantía del Thm 4.3. Las verificaciones numéricas y las simulaciones están en `../validation/`.
