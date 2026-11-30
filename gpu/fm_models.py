"""Tabular foundation models as quantile regressors with the category as an input.

Each model is fitted ONCE per episode set and returns the three levels at the same time: fit() stores the training
rows as context (no gradient step), predict_quantiles() returns an (n, len(levels)) array.

The category goes in as a categorical column of a pandas DataFrame, after the numeric covariates:
  TabPFN-3.5  declared categorical (pandas "category" dtype); the documentation says such a column is respected
              whatever its number of distinct values.
  TabICLv2    detected as categorical and ordinal-encoded by the library.
How each library treats a column with tens of thousands of levels is not documented; report it as is.

Calls checked against the documentation on 30 Nov 2026 (not run yet):
  TabPFNRegressor().fit(X, y); predict(X, output_type="quantiles", quantiles=[...]) -> list of (n,) arrays
  TabICLRegressor().fit(X, y); predict(X, output_type="quantiles", alphas=[...])     -> (n, len(alphas)) array
Unknowns to check in smoke_test.py: TabPFN's random_state argument, the TabICL predict signature.
"""
from __future__ import annotations

import numpy as np

LEVELS = (0.05, 0.5, 0.95)


def frame(X, g):
    """DataFrame with the numeric covariates and the category as a categorical column `group`."""
    import pandas as pd

    df = pd.DataFrame(np.asarray(X, np.float32), columns=[f"x{j}" for j in range(X.shape[1])])
    df["group"] = pd.Categorical(np.asarray(g).astype(str))
    return df


def drop_constant(X):
    """Indices of the columns that are not constant (the intercept column of the prepared files is dropped)."""
    X = np.asarray(X)
    return np.flatnonzero(X.std(axis=0) > 0)


class TabPFN:
    name = "TabPFN"

    def __init__(self, seed=0, device="cuda", version=None, **kw):
        self.seed, self.device, self.version, self.kw = seed, device, version, kw

    def fit(self, X, y, g):
        from tabpfn import TabPFNRegressor

        if self.version:
            from tabpfn.constants import ModelVersion
            self.model = TabPFNRegressor.create_default_for_version(getattr(ModelVersion, self.version))
        else:
            kw = dict(device=self.device, ignore_pretraining_limits=True, **self.kw)
            try:
                self.model = TabPFNRegressor(random_state=self.seed, **kw)
            except TypeError:                   # an argument the installed version does not take
                self.model = TabPFNRegressor(device=self.device)
        self.cols = drop_constant(X)
        self.model.fit(frame(np.asarray(X)[:, self.cols], g), np.asarray(y, float))
        return self

    def predict_quantiles(self, X, g, levels=LEVELS):
        out = self.model.predict(frame(np.asarray(X)[:, self.cols], g), output_type="quantiles", quantiles=list(levels))
        return np.column_stack([np.asarray(q, float) for q in out])


class TabICL:
    name = "TabICL"

    def __init__(self, seed=0, device="cuda", **kw):
        self.seed, self.device, self.kw = seed, device, kw

    def fit(self, X, y, g):
        from tabicl import TabICLRegressor

        self.model = TabICLRegressor(random_state=self.seed, device=self.device, **self.kw)
        self.cols = drop_constant(X)
        self.model.fit(frame(np.asarray(X)[:, self.cols], g), np.asarray(y, float))
        return self

    def predict_quantiles(self, X, g, levels=LEVELS):
        out = self.model.predict(frame(np.asarray(X)[:, self.cols], g), output_type="quantiles", alphas=list(levels))
        return np.asarray(out, float).reshape(len(X), len(levels))


class Dummy:
    """No GPU, no library: the empirical quantiles of the group in the context, else of everything. Only for
    checking the runner on a laptop; it is not a method of the paper."""
    name = "Dummy"

    def __init__(self, seed=0, **kw):
        pass

    def fit(self, X, y, g):
        y, g = np.asarray(y, float), np.asarray(g)
        self.all = y
        order = np.argsort(g, kind="stable")
        lab, start = np.unique(g[order], return_index=True)
        self.by = dict(zip(lab.tolist(), np.split(y[order], start[1:])))
        return self

    def predict_quantiles(self, X, g, levels=LEVELS):
        return np.array([np.quantile(self.by.get(k, self.all), levels) for k in np.asarray(g).tolist()])


MODELS = {"tabpfn": TabPFN, "tabicl": TabICL, "dummy": Dummy}
