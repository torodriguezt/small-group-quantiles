# Quantile prediction for many small groups

Research code for a paper in preparation on predicting conditional quantiles when the data come in thousands of
groups (hosts, stores, sellers, persons) and most groups have between one and three rows.

> **Status, 29 November 2026.** Work in progress. The code at the root of this repository was written but **has
> never been executed**; the numbers quoted in `docs/` come from the prototypes in `prototypes/`, which were run.
> Start with `bash run_all.sh tests smoke`.

## The idea in four lines

1. **Diagnosis.** In the usual quantile mixed model (asymmetric Laplace likelihood, Gaussian random intercept) the
   posterior of a group effect is an exact mixture of truncated normals. Its mode is an order statistic of the
   group's residuals, so a group with `n` rows can only reach coverages `k/(n+1)`.
2. **Two ends.** The posterior mean is a family of rules that runs from that order statistic to the shrunken mean
   of a Gaussian mixed model (BLUP). Proof in [docs/teorema_dos_extremos.pdf](docs/teorema_dos_extremos.pdf).
3. **What real data ask for.** With one observed row, the best rule is neither end: it has the shape of a hockey
   stick.
4. **Method.** Train the three parameters of the family per group-size class by leave-one-out pinball loss across
   groups, then add one conformal offset per size. Coverage holds in finite samples for each size.

## Layout

```
teb/                the package: exact posterior, trained family, m-shot harness, baselines
experiments/        simulation, real data, black-box competitors, tables, figures
tests/              pytest
run_all.sh          every stage, in order
raw/                raw data (three benchmark files included; see raw/README.md for the rest)
docs/
  HOJA_DE_RUTA.md   roadmap: results so far, week plan, checkpoint of 20 December   (Spanish)
  CODIGO.md         code guide: stages, methods, what to check on the first run     (Spanish)
  CAMBIOS_v04.md    what changed between manuscript versions 0.3 and 0.4            (Spanish)
  teorema_dos_extremos.{tex,pdf}   range lemma and two-ends theorem, with proofs
  memory/           working notes of the coding agent
paper/              LaTeX source of manuscript v0.4
prototypes/         the scripts that produced the numbers in the roadmap, and their outputs
CLAUDE.md           entry point for a coding agent
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh tests          # unit tests
bash run_all.sh prep           # raw/ -> data/*.npz, for every raw file present
bash run_all.sh smoke          # tiny end-to-end run: simulation, real data, black-box, tables
WORKERS=32 bash run_all.sh sim real blackbox oneshot theory tables
```

Stages can be relaunched; finished runs are skipped. Results go to `results/`, and
`results/tables/checkpoint.md` holds the verdict of the checkpoint. `numpy`, `scipy` and `pandas` are required;
`gpboost`, `lightgbm`, `catboost` and `torch` are optional and a model whose library is missing is skipped.

Estimated cost of the full run (extrapolated from the prototypes, not measured): 80–150 core-hours, most of it in
the black-box stage. `BB_REPS=2`, a single seed and no `--tune` cut that stage to about a third.

## Methods compared

| Name | What it is |
|---|---|
| `FAM` | **Proposed.** Trained family, residual channel chosen per size class |
| `TEB` | Exact posterior mean with one temperature (manuscript v0.4) |
| `BLUP`, `2STEP` | Gaussian mixed model; quantile regression on the shrunken group mean |
| `OS`, `MODE`, `EB` | Order statistic, posterior mode, untempered posterior mean |
| `AURORA`, `AURORA_KNN` | Order-statistic regression of Ignatiadis et al. (2023), with pinball loss |
| `GPB-FL`, `GPB-TKC` | GPBoost with the asymmetric Laplace likelihood |
| `LightGBM`, `CatBoost`, `Emb-add`, `Emb-MLP` | Trees and networks with the group as a categorical feature |

The full list and the checks for the first run are in [docs/CODIGO.md](docs/CODIGO.md).

## Data

Airbnb, Wages and AU imports come from the benchmark of Sigrist (2023),
[arXiv:2307.02071](https://arxiv.org/abs/2307.02071), and are in `raw/`. Vehicles and Rossmann are not
redistributed; [raw/README.md](raw/README.md) says where to put them.

## History

Until November 2026 this repository held the R code of the EM-INLA algorithm for hierarchical Bayesian quantile
regression. That code is preserved under the tag `em-inla-final`.
