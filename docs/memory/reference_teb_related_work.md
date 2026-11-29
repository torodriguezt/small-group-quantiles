---
name: teb-related-work-references
description: "External references found on 2026-11-29 for the TEB manuscript — the GPBoost Fisher–Laplace/TKC paper, the likely benchmark source, and the closest conformal precedent"
metadata:
  node_type: memory
  type: reference
  originSessionId: 97141c29-649b-404e-acea-a14df45fef66
  modified: 2026-11-29T11:01:34.295Z
---

References located by web search on 2026-11-29 for [[icml-teb-manuscript]]. They resolve or probably resolve the `todo_*` keys in `paper/references.bib`.

- **`todo_tkc` and the Fisher–Laplace citation (Prop 3.4 proof):** Andrea Nava and Fabio Sigrist, "Laplace Approximations for Mixed-Effects and Gaussian Process Quantile Regression", arXiv:2605.21197 (v1 2026-05-20, v2 2026-08-19). TKC = "triangular kernel curvature". GPBoost docs confirm the `asymmetric_laplace` / `quantile_regression` likelihood with Fisher–Laplace as default and a `_tkc` suffix.
  - It predicts latent effects by the posterior mode and estimates the ALD scale jointly by approximate marginal likelihood, so the manuscript is in effect a critique of this method in the small-group regime.
  - A web-fetch summary (not verified against the tables) says its simulations use group sizes 10, 100 and 500 and its real grouped data are Orthodont, Labor and Cars, so it may also be `todo_grouped`. Orthodont and Labor also ship with the `lqmm` R package.
- **`todo_benchmark` (confirmed 2026-11-29):** Fabio Sigrist, "A Comparison of Machine Learning Methods for Data with High-Cardinality Categorical Variables", arXiv:2307.02071. The repo github.com/fabsig/Compare_ML_HighCardinality_Categorical_Variables says in its README that it is the material of that paper; the user confirmed the paper's Airbnb, Wages and AUimport come from its `data/` folder. A note the user pasted attributed the benchmark to Pargent et al. / Simchoni and Rosset and to `sigrist2022gpboost`; the README does not support that.
  - The three files are in `raw/` and match Table 1 of the paper: Airbnb 49,976 rows / 39,393 hosts / 196 covariates; Wages 28,013 / 4,696; AUimport 125,602 / 4,999.
  - In `airbnb.csv.gz` the column `price` is already log(price); `ln_wage` is a log; `trade_usd` is in dollars.
  - Origin of the Airbnb data per the repo README: github.com/PouyaREZ/AirBnbPricePrediction (Rezazadeh, Nikolenko, Rezaei).
- **Missing from related work:** Fisch, Schuster, Jaakkola and Barzilay, "Few-shot Conformal Prediction with Auxiliary Tasks", ICML 2021 (PMLR 139; arXiv:2102.08898). Conformal calibration across exchangeable tasks with few examples per task, the closest precedent to the size-offset theorem.
- **Closest antecedent of the v0.5 method:** Ignatiadis, Saha, Sun and Muralidharan, "Empirical Bayes Mean Estimation With Nonparametric Errors Via Order Statistic Regression on Replicated Data" ("Aurora"), JASA 118(542):987–999, 2023; arXiv:1911.05970. I read it in full on 2026-11-29: equal K replicates per unit, target is the unit mean under squared loss, regression of a held-out replicate on the order statistics of the others (kNN or linear), asymptotic regret bounds; extensions mentioned are E[h(Z)] targets and covariates, not quantiles, prediction or coverage. The hold-out-and-regress principle is therefore not ours (also Johns 1957/1986, Krutchkoff 1967, Coey and Cunningham 2019). The comparison table is in `docs/HOJA_DE_RUTA.md`.
- **Group-level conformal for small areas:** Bersson and Hoff, "Optimal Conformal Prediction for Small Areas", Journal of Survey Statistics and Methodology 12(5):1464–1488, 2024; arXiv:2204.08122 (R package `fabPrediction`).
- **Under-coverage of quantile regression:** arXiv:2106.05515 (Bai et al., 2021; I recalled the authors as Bai, Mei, Wang, Xiong and the venue as NeurIPS 2021 from memory, not verified).
