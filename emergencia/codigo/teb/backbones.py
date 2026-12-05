"""Group-free backbones (v0.6): a model of y on the covariates WITHOUT the group, fitted out of sample.

The trained family is a head on residuals. With a linear backbone (A, B of teb.pipeline) the residuals of the fit
folds are almost out of sample, because the fit has few parameters. A flexible backbone overfits its training rows,
so its residuals must be cross-fitted: rows of the groups outside the fit folds are predicted by a model trained on
the fit rows; rows of the fit groups are predicted by cross-fitting BY GROUPS inside the fit folds. The residuals
that enter the training episodes and those of the test episodes are then both out of sample (Remark E.2 of v0.6).

Kinds
  "tree"    LightGBM regression (squared loss): a level-free backbone, as the mixed model of backbone B
  "treeq"   LightGBM with the quantile objective at level tau
  "mlp"     multilayer perceptron trained with the pinball loss at level tau: the body of the entity-embedding
            network of teb.blackbox (same widths, optimizer and stopping rule) without the embedding

Each fit stops early on 15% of the groups, held out by group. Costs `inner` + 1 fits per call.

Status: written on 30 Nov 2026 after the first full run, in which the embedding network beat the family with linear
backbones on vehicles, Rossmann and AU imports. "tree" is the function that was in teb.pipeline_v06.
"""
from __future__ import annotations

import numpy as np

KINDS = ("tree", "treeq", "mlp")


def _fit_tree(Xtr, ytr, Xva, yva, tau, threads, seed):
    import lightgbm as lgb

    kw = dict(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, n_jobs=threads, random_state=seed, verbose=-1)
    if tau is not None:
        kw.update(objective="quantile", alpha=float(tau))
    mdl = lgb.LGBMRegressor(**kw)
    if Xva.shape[0] >= 50 and Xtr.shape[0] >= 200:
        mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        mdl.set_params(n_estimators=300)
        mdl.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    return mdl.predict


class MLPQuantile:
    """Pinball-loss MLP on the covariates (no group). Same body and training loop as teb.blackbox.EmbeddingNet."""

    def __init__(self, tau, hidden=(64, 64), lr=2e-3, epochs=40, patience=5, batch=512, seed=0, threads=1):
        self.tau, self.hidden, self.lr, self.epochs = float(tau), tuple(hidden), lr, epochs
        self.patience, self.batch, self.seed, self.threads = patience, batch, seed, threads
        self.net, self.mu, self.sd = None, 0.0, 1.0

    def fit(self, Xtr, ytr, Xva=None, yva=None):
        import torch
        import torch.nn as nn

        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        Xtr = np.asarray(Xtr, np.float32)
        ytr = np.asarray(ytr, float)
        self.mu, self.sd = float(ytr.mean()), float(ytr.std()) or 1.0
        layers, d = [], Xtr.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        net = nn.Sequential(*layers)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        tau = self.tau

        def pinball(pred, target):
            e = target - pred
            return torch.mean(torch.maximum(tau * e, (tau - 1.0) * e))

        Xt = torch.from_numpy(Xtr)
        yt = torch.from_numpy(((ytr - self.mu) / self.sd).astype(np.float32))
        has_val = Xva is not None and len(Xva) >= 50
        if has_val:
            Xv = torch.from_numpy(np.asarray(Xva, np.float32))
            yv = torch.from_numpy(((np.asarray(yva, float) - self.mu) / self.sd).astype(np.float32))
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            net.train()
            perm = rng.permutation(Xtr.shape[0])
            for i in range(0, perm.size, self.batch):
                b = torch.from_numpy(perm[i:i + self.batch])
                opt.zero_grad()
                loss = pinball(net(Xt[b]).squeeze(-1), yt[b])
                loss.backward()
                opt.step()
            if not has_val:
                continue
            net.eval()
            with torch.no_grad():
                v = float(pinball(net(Xv).squeeze(-1), yv))
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net = net
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            out = self.net(torch.from_numpy(np.asarray(X, np.float32))).squeeze(-1).numpy().astype(float)
        return self.mu + self.sd * out


def _fit_mlp(Xtr, ytr, Xva, yva, tau, threads, seed):
    return MLPQuantile(tau, seed=seed, threads=threads).fit(Xtr, ytr, Xva, yva).predict


def crossfit_backbone(kind, y, X, gid, fit_rows, tau, rng, threads=1, inner=3, return_full=False):
    """Out-of-sample fitted values of the backbone `kind` for every row (see the module docstring).

    X has the intercept in column 0 (dropped here). Returns an array of the length of y; with return_full=True also
    the predictor fitted on all the fit rows (the one that serves new categories; it takes X without its column 0, and
    is None when every row belongs to a fit group)."""
    if kind not in KINDS:
        raise ValueError(f"unknown backbone {kind!r}; use one of {KINDS}")
    y = np.asarray(y, float)
    Z = np.asarray(X, float)[:, 1:]
    labels, inv = np.unique(gid, return_inverse=True)
    held = (rng.random(labels.size) < 0.15)[inv]                    # groups held out for early stopping
    part = rng.integers(0, inner, labels.size)[inv]                 # inner part of the group of every row
    seed = int(rng.integers(0, 2 ** 31 - 1))
    level = None if kind == "tree" else float(tau)
    fitter = _fit_mlp if kind == "mlp" else _fit_tree

    def fit(rows):
        tr, va = rows[~held[rows]], rows[held[rows]]
        return fitter(Z[tr], y[tr], Z[va], y[va], level, threads, seed)

    in_fit = np.zeros(labels.size, bool)
    in_fit[inv[fit_rows]] = True
    in_fit = in_fit[inv]                                            # row belongs to a group of the fit folds
    f = np.empty(y.size)
    out = ~in_fit
    full = None
    if out.any():
        full = fit(fit_rows)
        f[out] = full(Z[out])
    for w in range(inner):
        tr = fit_rows[part[fit_rows] != w]
        te = in_fit & (part == w)
        if te.any():
            f[te] = fit(tr)(Z[te])
    return (f, full) if return_full else f
