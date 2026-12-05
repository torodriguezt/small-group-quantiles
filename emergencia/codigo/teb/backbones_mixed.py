"""Backbones fitted jointly with the group effects, for the pilot of 3 Dec 2026 (experiments/pilot_backbone.py).

Why. On Rossmann, GPBoost with trees beats HSS at support sizes 3 to 10 (docs/BITACORA.md, 2 Dec 2026, 15:35).
The diagnosis there: the backbone of HSS is fitted on the covariates WITHOUT the group and stops early on held-out
groups, where the differences between groups dominate the error, so it leaves within-group variation unexplained
(about 70 rounds against 327 on the response centred by store). GPBoost fits its trees together with the group
effects. The two backbones here do the same, so that the head of HSS sits on a fixed part as good as GPBoost's:

  "mx"   mixed-effects boosting by backfitting, the boosting version of the mixed-effects random forest of Hajjem,
         Bellavance and Larocque (2014): trees at level tau on y minus the current group effects, then the group
         effects as Gaussian BLUPs (one variance ratio, profile likelihood, teb.baselines.lmm_fit) of the residuals,
         `iters` times. The first pass is the backbone TQ of HSS. Groups with one row are kept (centring the
         response by group would drop them, and they are 87% of the Airbnb hosts).
  "gb"   the fixed part of GPBoost with trees itself (GPBoostTreesRefined, the configuration of the competitor):
         HSS on this backbone against GPBoost differs ONLY in the rule applied to the support.

Both are cross-fitted by groups exactly as teb.backbones.crossfit_backbone (rows of the fit groups predicted by
models that never saw their group; other rows by a model on all the fit rows). The group effects themselves are
never part of the prediction: a backbone predicts from the covariates only, and the head of HSS does the rest.

GPBoostTreesRefined reproduces the change made on the other machine on 1 Dec 2026, 19:00 (docs/BITACORA.md), which
is not in this copy of teb/blackbox.py: likelihood "asymmetric_laplace_ssn_alm" (refined mode, marked experimental
by the library) and a guard that stops boosting at the first round slower than 20 times the median of the earlier
rounds and than 10 s (never in the first 20). The guard depends on the clock.

Status: unit-tested on synthetic data (tests/test_pilot.py); not run on the real datasets.
"""
from __future__ import annotations

import time

import numpy as np

from .backbones import _fit_tree
from .blackbox import GPBoostTrees


# ----------------------------------------------------------------------------------------------- GPBoost
class StallGuard:
    """gpboost callback: stop boosting when one round is much slower than the rounds before it."""
    order = 30

    def __init__(self, factor=20.0, min_seconds=10.0, min_rounds=20):
        self.factor, self.min_seconds, self.min_rounds = float(factor), float(min_seconds), int(min_rounds)
        self.times, self.last, self.stopped = [], None, None

    def __call__(self, env):
        now = time.time()
        if self.last is not None:
            dt = now - self.last
            if len(self.times) >= self.min_rounds and dt > self.min_seconds and dt > self.factor * np.median(self.times):
                import gpboost as gpb
                self.stopped = dict(round=int(env.iteration), seconds=float(dt), median=float(np.median(self.times)))
                raise gpb.callback.EarlyStopException(env.iteration, [])
            self.times.append(dt)
        self.last = now


class GPBoostTreesRefined(GPBoostTrees):
    """teb.blackbox.GPBoostTrees with the refined likelihood and the stall guard (see the module docstring), and
    `fixed(X)`, the prediction of its trees alone (no group effect)."""

    def __init__(self, tau, approx="fl", threads=1, rounds=300, params=None, refine="ssn_alm", stall_factor=20.0):
        super().__init__(tau, approx, threads, rounds, params)
        self.refine, self.stall_factor, self.stall = refine, stall_factor, None

    def fit(self, X, y, g):
        import gpboost as gpb
        lik = "asymmetric_laplace" if self.approx == "fl" else "asymmetric_laplace_tkc"
        if self.refine:
            lik += "_" + self.refine
        gp_model = gpb.GPModel(group_data=np.asarray(g), likelihood=lik, likelihood_additional_param=self.tau,
                               num_parallel_threads=self.threads)
        data = gpb.Dataset(np.asarray(X, float)[:, 1:], np.asarray(y, float))
        guard = StallGuard(self.stall_factor) if self.stall_factor else None
        self.bst = gpb.train(params=self.params, train_set=data, gp_model=gp_model, num_boost_round=self.rounds,
                             callbacks=[guard] if guard else None, verbose_eval=False)
        self.stall = guard.stopped if guard else None
        if self.stall:
            print(f"{self.name} stalled, boosting stopped at round {self.stall['round']} "
                  f"({self.stall['seconds']:.0f}s against {self.stall['median']:.2f}s)", flush=True)
        return self

    def fixed(self, X, g):
        pred = self.bst.predict(data=np.asarray(X, float)[:, 1:], group_data_pred=np.asarray(g), pred_latent=True)
        return np.asarray(pred["fixed_effect"], float).ravel()


# ----------------------------------------------------------------------------------------------- backfitting
def blup_effects(r, g):
    """Gaussian BLUP of a random intercept from the residuals r, row by row: n gamma / (1 + n gamma) times the mean
    of the group minus the overall intercept, with gamma by profile likelihood (teb.baselines.lmm_fit)."""
    from .baselines import lmm_fit
    r, g = np.asarray(r, float), np.asarray(g)
    fit = lmm_fit(r, np.ones((r.size, 1)), g)
    labels, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    dev = np.bincount(inv, weights=r - float(fit["beta"][0])) / n
    gam = float(fit["gamma"])
    return (n * gam / (1.0 + n * gam) * dev)[inv], gam


def fit_mixed_trees(Z, y, g, tr, va, tau, threads=1, seed=0, iters=3):
    """Mixed-effects boosting by backfitting (kind "mx"). tr: rows that fit the trees; va: rows of held-out groups,
    for early stopping only. Returns (predict function of the covariates, list of variance ratios by pass)."""
    rows = np.concatenate([tr, va])
    b = np.zeros(y.size)
    gammas = []
    f = None
    for it in range(int(iters)):
        f = _fit_tree(Z[tr], y[tr] - b[tr], Z[va], y[va] - b[va], tau, threads, seed)
        if it + 1 < iters:
            b[rows], gam = blup_effects(y[rows] - f(Z[rows]), g[rows])
            gammas.append(gam)
    return f, gammas


# ----------------------------------------------------------------------------------------------- cross-fitting
def crossfit_grouped(kind, y, X, gid, fit_rows, tau, rng, threads=1, inner=3, gpb_config=None, iters=3):
    """Out-of-sample fitted values of the backbone `kind` ("mx" or "gb") for every row, cross-fitted by groups as in
    teb.backbones.crossfit_backbone (same use of the random generator). Returns (values, description)."""
    if kind not in ("mx", "gb"):
        raise ValueError(f"unknown backbone {kind!r}; use 'mx' or 'gb'")
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    gid = np.asarray(gid)
    Z = X[:, 1:]
    labels, inv = np.unique(gid, return_inverse=True)
    held = (rng.random(labels.size) < 0.15)[inv]                    # groups held out for early stopping ("mx")
    part = rng.integers(0, inner, labels.size)[inv]
    seed = int(rng.integers(0, 2 ** 31 - 1))
    desc = dict(kind=kind, fits=[])

    def fit(rows):
        t0 = time.time()
        if kind == "mx":
            pred, gammas = fit_mixed_trees(Z, y, gid, rows[~held[rows]], rows[held[rows]], tau, threads, seed, iters)
            desc["fits"].append(dict(rows=int(rows.size), seconds=time.time() - t0, gammas=gammas))
            return pred
        model = GPBoostTreesRefined(tau, "fl", threads, **(gpb_config or {})).fit(X[rows], y[rows], gid[rows])
        desc["fits"].append(dict(rows=int(rows.size), seconds=time.time() - t0, stall=model.stall))
        return lambda Zn, ids: model.fixed(np.column_stack([np.ones(Zn.shape[0]), Zn]), ids)

    in_fit = np.zeros(labels.size, bool)
    in_fit[inv[fit_rows]] = True
    in_fit = in_fit[inv]
    f = np.empty(y.size)
    out = ~in_fit

    def apply(pred, sel):
        return pred(Z[sel]) if kind == "mx" else pred(Z[sel], gid[sel])

    if out.any():
        f[out] = apply(fit(fit_rows), out)
    for w in range(inner):
        tr = fit_rows[part[fit_rows] != w]
        te = in_fit & (part == w)
        if te.any():
            f[te] = apply(fit(tr), te)
    return f, desc
