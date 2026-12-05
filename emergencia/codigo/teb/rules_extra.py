"""Two competitors of the trained family that work on the same residuals and episodes (v0.6).

TRule     the Bayes rule of the conjugate location-scale model (Proposition C.2 of v0.6), with its four constants
          trained by the same criterion as the family: one vector (v0, gamma, a0, b0) for all support sizes,

              q(r) = v0 + lam_m (rbar - v0) + t_{tau; 2 a0 + m} sqrt((1 + lam_m / m) (2 b0 + SS + m (1 - lam_m) (rbar - v0)^2) / (2 a0 + m)),

          lam_m = m gamma / (1 + m gamma). It is the rule a reader who knows mixed-effects location-scale models
          will ask for: it uses the within-support sum of squares, which the family cannot use.
GBMRule   a gradient-boosting quantile regression of the query residual on the order statistics, the mean and the
          standard deviation of the support, one model per support size: the nonparametric learner of the same
          task (the family's nonparametric counterpart, with more capacity than the k-nearest-neighbour rule).

blp_ald   the predictor of the group effect used by the R package lqmm (Geraci and Bottai 2014; Geraci 2014,
          "Linear quantile mixed models: the lqmm package", Section 2.3): the BEST LINEAR predictor of a Gaussian
          random intercept under asymmetric Laplace errors, at the scales of the marginal likelihood. For a group
          with residuals r_1..r_n of the fixed part at level tau,

              u_hat = n s2 / (n s2 + v) (rbar - mu),   mu = sigma (1 - 2 tau) / (tau (1 - tau)),
                                                       v = sigma^2 (1 - 2 tau + 2 tau^2) / (tau (1 - tau))^2,

          mu and v being the mean and the variance of the error. It is a shrunken mean, the linear end of the
          family, with constants fixed by the likelihood and not trained. Here the scales are those of the exact
          marginal likelihood (teb.core.fit_eb); lqmm maximizes the same likelihood by numerical quadrature.
          add_lqmm adds it to the scorers of a fold as "LQMM". Added on 1 Dec 2026.

Status: TRule and GBMRule follow exploracion_v06/codigo/{e4_coherent,e2_real}.py, which were run on 29 Nov 2026.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import stats
from scipy.optimize import minimize

from .family import loo_loss


def t_rule(R, theta, tau, scale=1.0):
    """theta = (v0, log gamma, log a0, log b0), with v0 and sqrt(b0) in units of `scale`."""
    R = np.atleast_2d(np.asarray(R, float)) / scale
    v0, g, a, b = float(theta[0]), float(np.exp(theta[1])), float(np.exp(theta[2])), float(np.exp(theta[3]))
    m = R.shape[1]
    rb = R.mean(axis=1)
    ss = ((R - rb[:, None]) ** 2).sum(axis=1)
    lam = m * g / (1.0 + m * g)
    sc2 = (1.0 + lam / m) * (2.0 * b + ss + m * (1.0 - lam) * (rb - v0) ** 2) / (2.0 * a + m)
    return scale * (v0 + lam * (rb - v0) + stats.t.ppf(tau, 2.0 * a + m) * np.sqrt(sc2))


class TRule:
    """The t rule with one vector of constants for all support sizes and one trained offset per size."""

    def __init__(self, tau, scale, theta, offsets, criterion):
        self.tau, self.scale, self.theta, self.offsets, self.criterion = float(tau), float(scale), tuple(theta), offsets, criterion

    def summary(self, R):
        return t_rule(R, self.theta, self.tau, self.scale)

    def offset(self, m):
        if not self.offsets:
            return 0.0
        return self.offsets[m] if m in self.offsets else self.offsets[min(self.offsets, key=lambda j: abs(j - m))]

    def predict(self, R, intercept=True):
        R = np.atleast_2d(np.asarray(R, float))
        return self.summary(R) + (self.offset(R.shape[1]) if intercept else 0.0)

    def describe(self):
        return dict(theta=[float(t) for t in self.theta], scale=self.scale, criterion=float(self.criterion),
                    offsets={int(m): float(v) for m, v in self.offsets.items()})


def train_t(ep, tau, scale, weights: Optional[Dict[int, float]] = None, max_ep=6000, rng=None, maxiter=400) -> TRule:
    """ep: dict m -> (S, q). Criterion: weighted average over the sizes of the pinball loss with the best offset."""
    rng = np.random.default_rng(0) if rng is None else rng
    scale = float(scale) if scale > 0 else 1.0
    data = {}
    for m in sorted(ep):
        S, q = np.asarray(ep[m][0], float), np.asarray(ep[m][1], float)
        if q.size > max_ep:
            sel = rng.choice(q.size, max_ep, replace=False)
            S, q = S[sel], q[sel]
        if q.size:
            data[int(m)] = (S, q)
    w = {m: 1.0 for m in data} if weights is None else {m: float(weights.get(m, 0.0)) for m in data}
    tot = sum(w.values())
    w = {m: v / tot for m, v in w.items()}

    def parts(th):
        return {m: loo_loss(q - t_rule(S, th, tau, scale), tau) for m, (S, q) in data.items()}

    def obj(th):
        if not (abs(th[0]) < 10 and -6 < th[1] < 6 and -3 < th[2] < 7 and -8 < th[3] < 8):
            return 1e9
        val = sum(w[m] * p[0] for m, p in parts(th).items())
        return float(val) if np.isfinite(val) else 1e9

    best = (np.inf, None)
    for g in (0.3, 1.0, 3.0):
        for a in (2.0, 6.0, 30.0):
            st = np.array((0.0, np.log(g), np.log(a), np.log(a * 0.5)))
            res = minimize(obj, st, method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1e-9, maxiter=maxiter))
            if res.fun < best[0]:
                best = (float(res.fun), np.array(res.x, float))
    return TRule(tau, scale, best[1], {m: p[1] for m, p in parts(best[1]).items()}, best[0])


def support_features(S):
    """Order statistics of the support, plus its mean and standard deviation when it has two rows or more."""
    S = np.atleast_2d(np.asarray(S, float))
    Ss = np.sort(S, axis=1)
    if S.shape[1] == 1:
        return Ss
    return np.column_stack([Ss, S.mean(axis=1), S.std(axis=1)])


class GBMRule:
    """LightGBM quantile regression on the features of the support, one model per support size."""

    def __init__(self, tau, models):
        self.tau, self.models = float(tau), models

    def predict(self, R):
        R = np.atleast_2d(np.asarray(R, float))
        m = R.shape[1]
        if m not in self.models:
            raise KeyError(f"no model for support size {m}")
        return self.models[m].predict(support_features(R))


def train_gbm(ep, tau, groups: Optional[Dict[int, np.ndarray]] = None, rng=None, n_jobs=1) -> GBMRule:
    """ep: dict m -> (S, q); groups: dict m -> group label of each episode, used to hold out a fifth of the GROUPS
    for early stopping (episodes of one group share rows). Raises ImportError if LightGBM is missing."""
    import lightgbm as lgb
    rng = np.random.default_rng(0) if rng is None else rng
    models = {}
    for m in sorted(ep):
        S, q = np.asarray(ep[m][0], float), np.asarray(ep[m][1], float)
        n = q.size
        if n < 200:
            continue
        if groups is not None and m in groups:
            ug, inv = np.unique(np.asarray(groups[m]), return_inverse=True)
            va = (rng.random(ug.size) < 0.2)[inv]
        else:
            va = rng.random(n) < 0.2
        if va.sum() < 20 or (~va).sum() < 100:
            va = rng.random(n) < 0.2
        mdl = lgb.LGBMRegressor(objective="quantile", alpha=tau, n_estimators=800, learning_rate=0.03, num_leaves=8,
                                min_child_samples=max(20, n // 200), subsample=0.8, subsample_freq=1, n_jobs=n_jobs,
                                verbose=-1)
        mdl.fit(support_features(S[~va]), q[~va], eval_set=[(support_features(S[va]), q[va])], eval_metric="quantile",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        models[int(m)] = mdl
    return GBMRule(tau, models)


# ---------------------------------------------------------------------------------------------- lqmm-type predictor
def ald_moments(tau, sigma):
    """(mean, variance) of the asymmetric Laplace error with density proportional to exp{-rho_tau(e) / sigma}."""
    tau, sigma = float(tau), float(sigma)
    return sigma * (1.0 - 2.0 * tau) / (tau * (1.0 - tau)), sigma ** 2 * (1.0 - 2.0 * tau + 2.0 * tau ** 2) / (tau * (1.0 - tau)) ** 2


def blp_ald(R, tau, sigma, s2):
    """Best linear predictor of a random intercept N(0, s2) from the rows of R (one support per row)."""
    R = np.atleast_2d(np.asarray(R, float))
    n = R.shape[1]
    mu, v = ald_moments(tau, sigma)
    return n * s2 / (n * s2 + v) * (R.mean(axis=1) - mu)


def add_lqmm(scorers, info, tau, name="LQMM"):
    """Add the lqmm-type predictor to the scorers of teb.pipeline.fit_fold (it needs the exact EB fit: the scorer
    "OS" carries its residuals and `info` its scales). Returns the same dictionary."""
    if "OS" not in scorers or "sigma" not in info:
        return scorers
    from .pipeline import Scorer
    ra, sig, s2 = scorers["OS"].qres(1), float(info["sigma"]), float(info["s2"])
    scorers[name] = Scorer(name, lambda m: ra, lambda S: blp_ald(ra[np.asarray(S)], tau, sig, s2))
    return scorers
