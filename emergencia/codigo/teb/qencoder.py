"""Quantile target encoding of the category followed by LightGBM, a black-box competitor added on 1 Dec 2026.

The encoder is the one of Mougan, Masip, Nin and Pujol (2021), "Quantile Encoder: Tackling High Cardinality
Categorical Features in Regression Problems": the category is replaced by the tau-quantile of the response in its
rows, shrunk towards the global quantile with an additive smoothing a,

    enc(g) = (n_g q_g + a q) / (n_g + a),

and a category without rows gets the global quantile q. LightGBM with the quantile objective is then fitted on the
covariates and this one numeric column, so the group never enters as a categorical feature.

Two choices are ours, since the encoding is computed from the rows that train the model:
  * for the rows used to FIT the trees the encoding is cross-fitted (each row is encoded without its own fold of
    rows), so that a group with one row does not see its own response; at prediction time the encoding uses all
    the fitting rows of the group, which in the m-shot protocol are its support;
  * the smoothing a is chosen in `smoothings` on a held-out fifth of the rows, by the pinball loss after a common
    shift (every model is recalibrated afterwards anyway).

Same interface as the models of teb.blackbox: fit(X, y, g) with the intercept in column 0, predict(X, g).

Status: group_quantiles and encode are tested (tests/test_addon2.py); the model class was NOT executed. The
definition follows the paper and was not checked against the authors' package (sktools / category_encoders).
"""
from __future__ import annotations

import numpy as np

from .stats import check_loss


def group_quantiles(y, g, tau):
    """(labels, counts, tau-quantile of y in each group), groups in the order of np.unique."""
    y, g = np.asarray(y, float), np.asarray(g)
    order = np.lexsort((y, g))
    gs, ys = g[order], y[order]
    labels, start, counts = np.unique(gs, return_index=True, return_counts=True)
    # the empirical quantile of numpy's default ("linear") within each sorted block
    pos = (counts - 1) * float(tau)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, counts - 1)
    w = pos - lo
    return labels, counts, (1 - w) * ys[start + lo] + w * ys[start + hi]


def encode(g_new, labels, counts, quant, global_q, a):
    """Smoothed quantile encoding of the labels g_new; an unseen label gets global_q."""
    g_new = np.asarray(g_new)
    idx = np.searchsorted(labels, g_new)
    idx[idx >= labels.size] = 0
    seen = labels[idx] == g_new
    n = np.where(seen, counts[idx], 0).astype(float)
    q = np.where(seen, quant[idx], global_q)
    return (n * q + a * global_q) / (n + a)


class QuantileEncoderLGBM:
    def __init__(self, tau, threads=1, seed=0, smoothings=(1.0, 5.0, 20.0), folds=5, **params):
        self.tau, self.seed, self.folds = float(tau), int(seed), int(folds)
        self.smoothings = tuple(float(a) for a in smoothings)
        self.params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, n_jobs=threads, random_state=seed, verbose=-1)
        self.params.update(params)
        self.name = "QEnc-LGBM"
        self.model, self.a, self.table, self.global_q = None, None, None, None

    def _crossfit(self, y, g, a, fold):
        enc = np.empty(y.size)
        for v in range(self.folds):
            out = fold == v
            lab, cnt, qu = group_quantiles(y[~out], g[~out], self.tau)
            enc[out] = encode(g[out], lab, cnt, qu, float(np.quantile(y[~out], self.tau)), a)
        return enc

    def _fit_trees(self, Z, y):
        import lightgbm as lgb
        return lgb.LGBMRegressor(objective="quantile", alpha=self.tau, **self.params).fit(Z, y)

    def fit(self, X, y, g):
        X, y, g = np.asarray(X, float)[:, 1:], np.asarray(y, float), np.asarray(g)
        rng = np.random.default_rng([self.seed, 97])
        fold = rng.integers(0, self.folds, y.size)
        a = self.smoothings[0]
        if len(self.smoothings) > 1:
            held = rng.random(y.size) < 0.2
            best = None
            for cand in self.smoothings:
                enc_tr = self._crossfit(y[~held], g[~held], cand, fold[~held])
                lab, cnt, qu = group_quantiles(y[~held], g[~held], self.tau)
                enc_te = encode(g[held], lab, cnt, qu, float(np.quantile(y[~held], self.tau)), cand)
                mod = self._fit_trees(np.column_stack([X[~held], enc_tr]), y[~held])
                e = y[held] - mod.predict(np.column_stack([X[held], enc_te]))
                loss = float(np.mean(check_loss(e - np.quantile(e, self.tau), self.tau)))
                if best is None or loss < best[0]:
                    best = (loss, cand)
            a = best[1]
        self.a = float(a)
        self.model = self._fit_trees(np.column_stack([X, self._crossfit(y, g, self.a, fold)]), y)
        self.table = group_quantiles(y, g, self.tau)
        self.global_q = float(np.quantile(y, self.tau))
        return self

    def predict(self, X, g):
        lab, cnt, qu = self.table
        enc = encode(g, lab, cnt, qu, self.global_q, self.a)
        return self.model.predict(np.column_stack([np.asarray(X, float)[:, 1:], enc]))
