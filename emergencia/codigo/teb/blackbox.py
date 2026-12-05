"""Black-box competitors for the m-shot benchmark: GPBoost, gradient-boosted trees and an embedding network.

Each model implements
    fit(X, y, g)        X with an intercept in column 0, y the response, g the group label of every row
    predict(X, g)       the predicted tau-quantile of every row
A black box cannot condition on a group's rows in closed form, so in the m-shot protocol it is refitted on the
fit folds PLUS the support rows of the test groups, and then predicts the query rows (transductive refit).

Libraries are imported inside the classes, so this module loads without them; `available()` says which are
installed.

Status: NONE of this file has been executed. Calls follow the public documentation:
  * GPBoost: GPModel(group_data=..., likelihood="asymmetric_laplace", likelihood_additional_param=tau); the
    suffix "_tkc" selects the triangular-kernel-curvature approximation; Fisher-Laplace is the default; fit(y, X)
    needs the column of ones for an intercept; predict(..., predict_response=False)["mu"] is the latent
    predictor (fixed plus random effects), which for this likelihood is the quantile. Checked against
    gpboost.readthedocs.io on 29 Nov 2026 (version not shown there).
  * The tree-boosting variant (gpboost.train with a gp_model) was executed on 1 Dec 2026 with gpboost 1.8.0 on
    synthetic data with a nonlinear fixed part: the keywords are right and it recovers the nonlinearity that the
    linear model misses. It is off by default; experiments/run_addon.py runs it on the episodes of the main run.
On the first run, check that the raw coverage of each model for the largest support size is near tau: a model
that returned a mean instead of a quantile would show coverage near 0.5 at every level.
"""
from __future__ import annotations

import importlib.util

import numpy as np

from .stats import check_loss


def available():
    """Which optional libraries are installed."""
    return {lib: importlib.util.find_spec(lib) is not None for lib in ("gpboost", "lightgbm", "catboost", "torch")}


class GPBoostLinear:
    """Linear quantile mixed model of GPBoost: fixed effects x'beta, one grouped random intercept, asymmetric
    Laplace likelihood. approx = "fl" (Fisher-Laplace, the default of the library) or "tkc"."""

    def __init__(self, tau, approx="fl", threads=1, fit_params=None):
        self.tau, self.approx, self.threads = float(tau), approx, threads
        self.fit_params = dict(fit_params or {})
        self.name = f"GPB-{approx.upper()}"
        self.model = None

    def fit(self, X, y, g):
        import gpboost as gpb
        lik = "asymmetric_laplace" if self.approx == "fl" else "asymmetric_laplace_tkc"
        self.model = gpb.GPModel(group_data=np.asarray(g), likelihood=lik, likelihood_additional_param=self.tau,
                                 num_parallel_threads=self.threads)
        params = dict(trace=False)
        params.update(self.fit_params)
        # GPBoost fails ("scale = nan") on a rank-deficient X: keep a maximal set of independent columns
        from scipy.linalg import qr
        X = np.asarray(X, float)
        _, r, piv = qr(X, mode="economic", pivoting=True)
        d = np.abs(np.diag(r))
        self.cols = np.sort(piv[: int(np.sum(d > 1e-8 * d[0]))])
        self.model.fit(y=np.asarray(y, float), X=X[:, self.cols], params=params)
        return self

    def predict(self, X, g):
        X = np.asarray(X, float)[:, self.cols]
        pred = self.model.predict(X_pred=X, group_data_pred=np.asarray(g), predict_var=False,
                                  predict_response=False)
        return np.asarray(pred["mu"], float).ravel()


class GPBoostTrees:
    """GPBoost algorithm: boosted trees for the fixed part plus a grouped random intercept, asymmetric Laplace
    likelihood; the prediction is the trees plus the predicted effect of the group, as in GPBoostLinear.

    With this likelihood the boosting overfits quickly: on 2,000 groups of Wages (1 Dec 2026) trees of depth 6
    with learning rate 0.05 were worse than the pooled regression after 300 rounds (+80% at level 0.9), while small
    trees with learning rate 0.01 gained 19%, against 12% for the linear model. The defaults are therefore small
    trees and a small step, and the number of rounds must be tuned (TUNE_GRID, --tune)."""

    def __init__(self, tau, approx="fl", threads=1, rounds=300, params=None):
        self.tau, self.approx, self.threads, self.rounds = float(tau), approx, threads, rounds
        self.params = dict(learning_rate=0.01, max_depth=3, num_leaves=8, min_data_in_leaf=50, verbose=-1,
                           num_threads=threads)
        self.params.update(params or {})
        self.name = f"GPBtree-{approx.upper()}"
        self.bst = None

    def fit(self, X, y, g):
        import gpboost as gpb
        lik = "asymmetric_laplace" if self.approx == "fl" else "asymmetric_laplace_tkc"
        gp_model = gpb.GPModel(group_data=np.asarray(g), likelihood=lik, likelihood_additional_param=self.tau,
                               num_parallel_threads=self.threads)
        data = gpb.Dataset(np.asarray(X, float)[:, 1:], np.asarray(y, float))
        self.bst = gpb.train(params=self.params, train_set=data, gp_model=gp_model, num_boost_round=self.rounds)
        return self

    def predict(self, X, g):
        pred = self.bst.predict(data=np.asarray(X, float)[:, 1:], group_data_pred=np.asarray(g), pred_latent=True)
        return np.asarray(pred["fixed_effect"], float).ravel() + np.asarray(pred["random_effect_mean"], float).ravel()


def _frame(X, g, cats=None):
    """Features without the intercept plus the group as a pandas categorical with fixed categories."""
    import pandas as pd
    X = np.asarray(X, float)
    df = pd.DataFrame(X[:, 1:], columns=[f"x{j}" for j in range(1, X.shape[1])])
    g = np.asarray(g)
    if cats is None:
        cats = np.unique(g)
    df["grp"] = pd.Categorical(g, categories=cats)
    return df, cats


class LightGBMQuantile:
    """LightGBM with the quantile objective and the group identifier as a categorical feature.

    Four settings of the library hide rare categories; the first three are changed here so that the model can
    use a group with one or two rows:
      * `min_data_per_group` (100 by default) is set to 1;
      * the number of bins of the group column (`max_bin` is 255 by default, which also limits how many
        categories get their own bin) is raised to the number of groups, up to `max_cat_bins`, through
        `max_bin_by_feature`, so that the covariates keep the default 255 bins;
      * `min_data_in_bin` (3 by default) is set to 1: a category with fewer rows than this is merged with the
        missing values, so with the default a test group with one or two support rows was invisible;
      * `cat_smooth`: a category with fewer rows than this value is left out of the categorical splits. It stays
        at 10 in the default setting and is 1 in settings of TUNE_GRID, which `tune` picks when groups matter.
    In the run of 29 Nov 2026 the third one was missing: with the tuned settings the loss of this model was that
    of the pooled predictor for m = 1 and 2 and dropped at m = 3 (AU imports and Rossmann, tau = 0.5)."""

    def __init__(self, tau, threads=1, seed=0, max_cat_bins=65535, **params):
        self.tau = float(tau)
        self.max_cat_bins = int(max_cat_bins)
        self.params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, cat_smooth=10.0, cat_l2=10.0,
                           min_data_per_group=1, min_data_in_bin=1, n_jobs=threads, random_state=seed, verbose=-1)
        self.params.update(params)
        self.name = "LightGBM"
        self.model, self.cats = None, None

    def fit(self, X, y, g):
        import lightgbm as lgb
        df, self.cats = _frame(X, g)
        params = dict(self.params)
        if "max_bin" not in params and "max_bin_by_feature" not in params:      # the group is the last column
            cat_bins = int(max(255, min(len(self.cats) + 1, self.max_cat_bins)))
            params["max_bin_by_feature"] = [255] * (df.shape[1] - 1) + [cat_bins]
        self.model = lgb.LGBMRegressor(objective="quantile", alpha=self.tau, **params)
        self.model.fit(df, np.asarray(y, float))            # the pandas categorical column is detected
        return self

    def predict(self, X, g):
        df, _ = _frame(X, g, self.cats)
        return np.asarray(self.model.predict(df), float)


class CatBoostQuantile:
    """CatBoost with the quantile loss; the group enters through ordered target statistics."""

    def __init__(self, tau, threads=1, seed=0, **params):
        self.tau = float(tau)
        self.params = dict(iterations=600, learning_rate=0.05, depth=6, random_seed=seed, thread_count=threads,
                           verbose=False, allow_writing_files=False)
        self.params.update(params)
        self.name = "CatBoost"
        self.model = None

    @staticmethod
    def _pool(X, g, y=None):
        import pandas as pd
        from catboost import Pool
        X = np.asarray(X, float)
        df = pd.DataFrame(X[:, 1:], columns=[f"x{j}" for j in range(1, X.shape[1])])
        df["grp"] = np.asarray(g).astype(str)
        return Pool(data=df, label=None if y is None else np.asarray(y, float), cat_features=["grp"])

    def fit(self, X, y, g):
        from catboost import CatBoostRegressor
        self.model = CatBoostRegressor(loss_function=f"Quantile:alpha={self.tau}", **self.params)
        self.model.fit(self._pool(X, g, y))
        return self

    def predict(self, X, g):
        return np.asarray(self.model.predict(self._pool(X, g)), float)


class EmbeddingNet:
    """Network with an embedding of the group, trained with the pinball loss (PyTorch).

    additive=True   x'beta + e_g with a scalar embedding and weight decay on the embeddings only: the model of
                    Proposition 3.4 of v0.4, whose minimizer is the joint posterior mode.
    additive=False  an MLP on [x, embedding of dimension emb_dim]: the usual entity-embedding network.
    The weight decay acts on the embeddings only. Training stops when the pinball loss on held-out rows (one
    row of 15% of the training groups with at least two rows) has not improved for `patience` epochs, and the
    best weights are restored."""

    def __init__(self, tau, additive=False, emb_dim=8, hidden=(64, 64), weight_decay=1e-4, lr=2e-3, epochs=40,
                 patience=5, batch=512, seed=0, threads=1, early_stopping=True):
        self.tau, self.additive, self.emb_dim, self.hidden = float(tau), additive, emb_dim, tuple(hidden)
        self.weight_decay, self.lr, self.epochs, self.patience = weight_decay, lr, epochs, patience
        self.batch, self.seed, self.threads = batch, seed, threads
        self.early_stopping = bool(early_stopping)        # False: all rows, `epochs` epochs, the last weights kept
        self.name = "Emb-add" if additive else "Emb-MLP"
        self.history = []
        self.net, self.index, self.mu, self.sd = None, None, 0.0, 1.0

    def _codes(self, g):
        return np.array([self.index.get(k, 0) for k in np.asarray(g).tolist()], dtype=np.int64)

    def fit(self, X, y, g):
        import torch
        import torch.nn as nn

        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, np.float32)[:, 1:]
        y = np.asarray(y, float)
        g = np.asarray(g)
        self.mu, self.sd = float(y.mean()), float(y.std()) or 1.0
        ys = ((y - self.mu) / self.sd).astype(np.float32)
        labels = np.unique(g)
        self.index = {k: i + 1 for i, k in enumerate(labels.tolist())}        # 0 is kept for unseen groups
        codes = self._codes(g)
        p, n_groups = X.shape[1], labels.size
        additive, emb_dim, hidden = self.additive, self.emb_dim, self.hidden

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(n_groups + 1, 1 if additive else emb_dim)
                nn.init.zeros_(self.emb.weight)
                if additive:
                    self.body = nn.Linear(p, 1)
                else:
                    layers, d = [], p + emb_dim
                    for h in hidden:
                        layers += [nn.Linear(d, h), nn.ReLU()]
                        d = h
                    layers.append(nn.Linear(d, 1))
                    self.body = nn.Sequential(*layers)

            def forward(self, x, c):
                e = self.emb(c)
                if additive:
                    return self.body(x).squeeze(-1) + e.squeeze(-1)
                return self.body(torch.cat([x, e], dim=1)).squeeze(-1)

        net = Net()
        opt = torch.optim.Adam([{"params": net.emb.parameters(), "weight_decay": self.weight_decay},
                                {"params": net.body.parameters(), "weight_decay": 0.0}], lr=self.lr)
        tau = self.tau

        def pinball(pred, target):
            e = target - pred
            return torch.mean(torch.maximum(tau * e, (tau - 1.0) * e))

        # validation rows: one row of a sample of the groups with at least two training rows
        order = np.argsort(codes, kind="stable")
        _, start, cnt = np.unique(codes[order], return_index=True, return_counts=True)
        multi = np.where(cnt >= 2)[0]
        chosen = multi[rng.random(multi.size) < 0.15]
        if not self.early_stopping:
            chosen = chosen[:0]
        val = order[start[chosen] + (rng.random(chosen.size) * cnt[chosen]).astype(int)]
        is_val = np.zeros(y.size, bool)
        is_val[val] = True
        tr = np.where(~is_val)[0]
        Xt, yt, ct = torch.from_numpy(X), torch.from_numpy(ys), torch.from_numpy(codes)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            net.train()
            perm = rng.permutation(tr)
            for i in range(0, perm.size, self.batch):
                b = torch.from_numpy(perm[i:i + self.batch])
                opt.zero_grad()
                loss = pinball(net(Xt[b], ct[b]), yt[b])
                loss.backward()
                opt.step()
            if val.size == 0:
                if not self.early_stopping:
                    with torch.no_grad():
                        self.history.append(float(pinball(net(Xt[tr], ct[tr]), yt[tr])))
                continue
            net.eval()
            with torch.no_grad():
                vb = torch.from_numpy(val)
                v = float(pinball(net(Xt[vb], ct[vb]), yt[vb]))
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

    def predict(self, X, g):
        import torch
        X = torch.from_numpy(np.asarray(X, np.float32)[:, 1:])
        c = torch.from_numpy(self._codes(g))
        with torch.no_grad():
            out = self.net(X, c).numpy().astype(float)
        return self.mu + self.sd * out


def default_models(tau, which=("gpboost", "lightgbm", "catboost", "nn"), threads=1, seed=0, config=None):
    """Models to run, restricted to the installed libraries. `config` maps a model name to keyword arguments
    (for instance the result of `tune`)."""
    have, config = available(), dict(config or {})
    models = []
    if "gpboost" in which and have["gpboost"]:
        models += [GPBoostLinear(tau, "fl", threads), GPBoostLinear(tau, "tkc", threads)]
    if "gpboost_trees" in which and have["gpboost"]:
        models.append(GPBoostTrees(tau, "fl", threads, **config.get("GPBtree-FL", {})))
    if "lightgbm" in which and have["lightgbm"]:
        models.append(LightGBMQuantile(tau, threads=threads, seed=seed, **config.get("LightGBM", {})))
    if "catboost" in which and have["catboost"]:
        models.append(CatBoostQuantile(tau, threads=threads, seed=seed, **config.get("CatBoost", {})))
    if "nn" in which and have["torch"]:
        models.append(EmbeddingNet(tau, additive=True, seed=seed, threads=threads, **config.get("Emb-add", {})))
        models.append(EmbeddingNet(tau, additive=False, seed=seed, threads=threads, **config.get("Emb-MLP", {})))
    return models


# candidate settings for `tune`: the parameters that decide how much a rare category is trusted
TUNE_GRID = {
    "LightGBM": [dict(), dict(min_child_samples=5, cat_smooth=1.0, cat_l2=1.0),
                 dict(min_child_samples=50, cat_smooth=50.0, cat_l2=50.0), dict(num_leaves=127, n_estimators=600),
                 dict(min_child_samples=5, cat_smooth=1.0, cat_l2=10.0, max_cat_threshold=256)],
    "CatBoost": [dict(), dict(depth=8), dict(l2_leaf_reg=10.0)],
    # rounds and step first (they decide the fit); the last entry has more capacity, for large datasets
    "GPBtree-FL": [dict(), dict(rounds=100), dict(rounds=1000), dict(params=dict(learning_rate=0.05)),
                   dict(rounds=600, params=dict(learning_rate=0.05, max_depth=6, num_leaves=31, min_data_in_leaf=20))],
    "Emb-add": [dict(weight_decay=w) for w in (0.0, 1e-5, 1e-4, 1e-3, 1e-2)],
    "Emb-MLP": [dict(weight_decay=w) for w in (0.0, 1e-5, 1e-4, 1e-3, 1e-2)],
}


def tune(make, grid, X, y, gid, fit_groups, tau, rng, sizes=(1, 2, 3), frac=0.2):
    """Pick the setting of `grid` with the smallest pinball loss on an inner m-shot task built inside the fit
    folds: a fraction of the fit groups is held out, each gives a random support of m rows (m in `sizes`) and
    one query; the model is trained on the remaining groups plus the supports and scored on the queries after a
    common shift (the tau-quantile of its errors), since every model is recalibrated afterwards anyway.

    make(**kwargs) builds a model. Returns (best kwargs, list of (loss, kwargs))."""
    from .episodes import forecast_time, in_time_order
    t_fc = forecast_time(X)                          # forecast episodes: the latest row drawn is the query
    fit_groups = [np.asarray(r) for r in fit_groups]
    held = rng.random(len(fit_groups)) < frac
    train = [r for r, h in zip(fit_groups, held) if not h]
    sup, qry = [], []
    for r, h in zip(fit_groups, held):
        if not h or r.size < 2:
            continue
        feas = [m for m in sizes if r.size >= m + 1]
        if not feas:
            continue
        m = int(rng.choice(feas))
        pick = in_time_order(rng.choice(r, m + 1, replace=False), t_fc)
        sup.append(pick[:m])
        qry.append(pick[m])
    if not qry:
        return dict(grid[0]), []
    rows = np.concatenate(train + sup)
    qry = np.asarray(qry)
    results = []
    for kw in grid:
        try:
            model = make(**kw).fit(X[rows], y[rows], gid[rows])
            e = y[qry] - model.predict(X[qry], gid[qry])
            loss = float(np.mean(check_loss(e - np.quantile(e, tau), tau)))
        except Exception as exc:                      # a failed setting is skipped, not fatal
            print(f"   tune: setting {kw} failed: {type(exc).__name__}: {exc}", flush=True)
            loss = float("inf")
        results.append((loss, dict(kw)))
    best = min(results, key=lambda t: t[0])
    return dict(best[1]), results
