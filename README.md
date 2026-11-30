# Hockey-stick shrinkage

Code for the paper *Hockey-Stick Shrinkage for Few-Shot Quantile Prediction* (in preparation).

The problem: you want the 95% quantile of a price, a wage or a sales figure, and the data come in thousands of
groups (hosts, workers, products, stores), most of which you have seen once or twice. The standard tools for this,
quantile mixed models, GPBoost and networks with an embedding of the category, all end up predicting an order
statistic of the group. With one observation that bound holds about half of the time instead of 95%.

What we do instead is take the posterior mean of the same model, treat it as a family of prediction rules with
four parameters, and train those parameters on the task itself: predict one observation of a group from the
others. With a single observation the rule it learns is flat on one side and follows the data on the other, which
is where the name comes from. One conformal offset per number of observations then gives finite-sample coverage.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh tests prep smoke                  # unit tests, data, a tiny end-to-end run
PY=.venv/bin/python WORKERS=8 bash run_v06.sh real blackbox tables
python experiments/run_sim_v06.py --workers 8     # simulation with known quantiles
```

Every stage can be relaunched; finished runs are skipped. Results go to `results/`. `numpy`, `scipy` and `pandas`
are required; `gpboost`, `lightgbm`, `catboost` and `torch` are optional, and a model whose library is missing is
skipped.

The black-box stage is the slow one: roughly a day on an 8-core laptop for three seeds. The tabular foundation
models (TabPFN, TabICL) need a GPU and live in their own folder; see [gpu/README.md](gpu/README.md).

## What's where

```
teb/            the package: exact posterior, the trained family (family_one.py), backbones, baselines
experiments/    real data, black-box competitors, simulation, aggregation
gpu/            TabPFN-3.5 and TabICLv2 on the same episodes, for a rented GPU
tests/          pytest
raw/            raw data (three benchmark files included; raw/README.md says where to put the others)
docs/           working notes, mostly in Spanish
prototypes/     the early scripts and their outputs
```

In the result files the method of the paper is `FAM1_BB` (the family on the backbone picked by the training
criterion). The other names are explained in [docs/CODIGO.md](docs/CODIGO.md).

## Data

Airbnb, Wages and AU imports come from the benchmark of Sigrist (2023),
[arXiv:2307.02071](https://arxiv.org/abs/2307.02071), and are included in `raw/`. Vehicles (Craigslist listings) and
Rossmann (store sales) come from Kaggle and are not redistributed here.

## History

Until November 2026 this repository held R code for EM-INLA in hierarchical Bayesian quantile regression. That
code is kept under the tag `em-inla-final`.
