"""The family with one temperature per support row (v0.6, exploratory): rows near the query count more.

Motivation (run of 29 Nov 2026 and its diagnosis of 30 Nov). The embedding network beat the family on panel data
(AU imports, wages) and on the used cars by more as the support grew. The family treats the rows of a group as
exchangeable: the group effect is one number. In those data it is a function of a covariate z (the year, the age of
the car), so the support rows close to the query in z say more about it than the far ones. A best linear predictor
with a random intercept plus an OU process in z, on the residuals of the POOLED linear fit, already beats the
network for supports of three rows or more on AU imports and wages (scratch script e3_time_kernel.py).

The rule. Give support row j the weight w_j in (0, 1] and use the working posterior

    pi(u) proportional to  exp( - sum_j w_j rho_p((r_j - u) / sigma) )  N(u; 0, s^2).

A weight is a temperature of that row (w_j = 1 for all j is the family of teb.family_one; TEB of v0.4 has one
temperature for all rows). The posterior is still a mixture of truncated normals: on the interval between the
k-th and (k+1)-th sorted residuals,

    log pi(u) = -(u - mu_k)^2 / (2 s^2) + mu_k^2 / (2 s^2) + (C_k - p C_n) / sigma + const,
    mu_k = (s^2 / sigma) (p W_n - W_k),    W_k = sum of the weights and C_k = sum of w_j r_j over the k smallest
    residuals,

which is Proposition 3.1 of v0.4 with counts replaced by sums of weights. Its mode is a weighted quantile of the
residuals and the centers; as sigma -> 0 it is the weighted p-quantile of the support, and as s -> infinity with
s / sigma fixed it is a shrunken weighted mean (a kernel smoother of the support residuals around the query).

Weights:  w_j = rho + (1 - rho) exp(-|z_j - z_q| / ell),  z the index covariate in standard-deviation units.
ell -> infinity or rho = 1 give the unweighted family. The shape at a support of total weight W is p + c / W.

Coverage. The summary is a fixed function of the support rows and of the COVARIATES of the query once the other
folds are given, so the size offsets keep their guarantee: the proof only needs the score to be a fixed function of
the tuple (support, query), drawn in the same way for the calibration groups and for the test groups.

Status: written and run on 30 Nov 2026. `post_mean_w` is checked against teb.core for unit weights and against
quadrature for random weights (tests/test_family_kernel.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm

from .core import log_phi_diff
from .family import LK_BOUNDS, LS_BOUNDS, loo_loss
from .family_one import C_BOUND, P_BOUNDS

LL_BOUNDS = (-5.0, 6.0)                 # log of the range ell, in standard deviations of the index covariate
GRID_LL = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.5, 6.0)
GRID_RHO = (0.0, 0.1, 0.3, 0.6)
STEPS = np.array([0.1, 0.3, 0.4, 0.4, 0.7, 0.15])        # first moves of (p, c, log s, log kappa, log ell, rho)
UPPER = np.array([P_BOUNDS[1], C_BOUND, LS_BOUNDS[1], LK_BOUNDS[1], LL_BOUNDS[1], 1.0])


def post_mean_w(R, Wt, p, sigma, s2, max_elems=2_000_000):
    """Posterior mean of the weighted working model for a (B, m) matrix of residuals R and weights Wt (same shape,
    non-negative). `p` is the shape (any real number), a scalar or a (B,) array."""
    R = np.atleast_2d(np.asarray(R, float))
    Wt = np.atleast_2d(np.asarray(Wt, float))
    B, m = R.shape
    if m == 0:
        return np.zeros(B)
    p = np.broadcast_to(np.asarray(p, float), (B,))
    out = np.empty(B)
    step = max(1, max_elems // (m + 1))
    s = float(np.sqrt(s2))
    for i in range(0, B, step):
        r, w, pp = R[i:i + step], Wt[i:i + step], p[i:i + step, None]
        order = np.argsort(r, axis=1)
        rs = np.take_along_axis(r, order, axis=1)
        ws = np.take_along_axis(w, order, axis=1)
        z = np.zeros((rs.shape[0], 1))
        Wk = np.concatenate([z, np.cumsum(ws, axis=1)], axis=1)                 # W_0 .. W_m
        Ck = np.concatenate([z, np.cumsum(ws * rs, axis=1)], axis=1)            # C_0 .. C_m
        mu = (s2 / sigma) * (pp * Wk[:, -1:] - Wk)
        lo = np.concatenate([np.full_like(z, -np.inf), rs], axis=1)
        hi = np.concatenate([rs, np.full_like(z, np.inf)], axis=1)
        a, b = (lo - mu) / s, (hi - mu) / s
        ld = log_phi_diff(a, b)
        logw = (Ck - pp * Ck[:, -1:]) / sigma + mu ** 2 / (2 * s2) + ld
        wk = np.exp(logw - logsumexp(logw, axis=1, keepdims=True))
        ok = np.isfinite(ld)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            fa, fb = np.isfinite(a) & ok, np.isfinite(b) & ok
            ra = np.where(fa, np.exp(norm.logpdf(np.where(fa, a, 0.0)) - np.where(ok, ld, 0.0)), 0.0)
            rb = np.where(fb, np.exp(norm.logpdf(np.where(fb, b, 0.0)) - np.where(ok, ld, 0.0)), 0.0)
        out[i:i + step] = np.sum(wk * np.where(ok, mu + s * (ra - rb), 0.0), axis=1)
    return out


def kernel_weights(D, log_ell, rho=0.0):
    """Weights of the support rows from their distances D (B, m) to the query in the index covariate."""
    return rho + (1.0 - rho) * np.exp(-np.asarray(D, float) / float(np.exp(log_ell)))


def rule_kernel(R, D, theta, scale=1.0):
    """Centered member with kernel weights. theta = (p, c, log s, log kappa, log ell, rho); s in units of `scale`.

    g(r) = M_q(r; w) - M_q(0; w) with q = p + c / W, W the total weight of the support."""
    p, c, ls, lk, ll, rho = (float(t) for t in theta)
    R = np.atleast_2d(np.asarray(R, float))
    W = kernel_weights(D, ll, rho)
    s = float(np.exp(ls)) * scale
    sigma = s / float(np.exp(lk))
    shape = p + c / np.maximum(W.sum(axis=1), 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        both = post_mean_w(np.concatenate([R, np.zeros_like(R)]), np.concatenate([W, W]),
                           np.concatenate([shape, shape]), sigma, s * s)
    return both[:R.shape[0]] - both[R.shape[0]:]


def _in_box(th) -> bool:
    return (P_BOUNDS[0] <= th[0] <= P_BOUNDS[1] and abs(th[1]) <= C_BOUND and LS_BOUNDS[0] <= th[2] <= LS_BOUNDS[1]
            and LK_BOUNDS[0] <= th[3] <= LK_BOUNDS[1] and LL_BOUNDS[0] <= th[4] <= LL_BOUNDS[1] and 0.0 <= th[5] <= 1.0)


@dataclass
class KernelRule:
    """A trained kernel-weighted rule for every support size, with one trained offset per size."""
    tau: float
    scale: float
    theta: Tuple[float, ...]                    # (p, c, log s, log kappa, log ell, rho)
    offsets: Dict[int, float]
    loss_by_m: Dict[int, float]
    criterion: float
    criterion_start: float                      # criterion of the unweighted member it started from

    def summary(self, R, D):
        return rule_kernel(R, D, self.theta, self.scale)

    def offset(self, m: int) -> float:
        if not self.offsets:
            return 0.0
        return self.offsets[m] if m in self.offsets else self.offsets[min(self.offsets, key=lambda j: abs(j - m))]

    def predict(self, R, D, intercept=True):
        R = np.atleast_2d(np.asarray(R, float))
        return self.summary(R, D) + (self.offset(R.shape[1]) if intercept else 0.0)

    def describe(self):
        return dict(theta=[float(t) for t in self.theta], tau=float(self.tau), scale=float(self.scale),
                    criterion=float(self.criterion), criterion_start=float(self.criterion_start),
                    range=float(np.exp(self.theta[4])), floor=float(self.theta[5]),
                    offsets={int(m): float(v) for m, v in self.offsets.items()},
                    loss_by_m={int(m): float(v) for m, v in self.loss_by_m.items()})


def start_from(theta, path, tau):
    """(p, c, log s, log kappa) of a member of teb.family_one given in the coordinates of its path: "p" has c = 0,
    "c" has p = tau, "pc" has both. Since 3 Dec 2026 the default path is "p" and its theta has three numbers."""
    th = [float(t) for t in theta]
    if path == "p":
        return (th[0], 0.0, th[1], th[2])
    if path == "c":
        return (float(tau), th[0], th[1], th[2])
    if path == "pc":
        return tuple(th)
    raise ValueError(f"unknown path {path!r}")


def train_kernel(ep, tau, scale, start: Sequence[float], weights: Optional[Dict[int, float]] = None, max_ep: int = 6000,
                 rng=None, maxiter: int = 300, free_floor: bool = True, free_center: bool = True) -> KernelRule:
    """Train the kernel-weighted rule for all the support sizes in `ep`.

    ep     dict m -> (S, q, D): (E, m) support residuals, (E,) query residuals, (E, m) distances to the query
    start  (p, c, log s, log kappa) of an unweighted member (teb.family_one.train_one on the same episodes); the
           search profiles the range and the floor on a grid from it and then moves all the parameters
    Criterion: as in teb.family_one, the weighted average over the sizes of the pinball loss with the best offset
    of each size. The unweighted start is a member (rho = 1), so the criterion cannot end above it.
    free_center=False keeps c at its starting value (the three-parameter family: c = 0), so the rule has the three
    parameters of the family plus the range and the floor of the weights."""
    if len(start) < 4:
        raise ValueError("train_kernel: start must be (p, c, log s, log kappa); convert a three-parameter theta "
                         "with teb.family_kernel.start_from")
    rng = np.random.default_rng(0) if rng is None else rng
    scale = float(scale) if scale > 0 else 1.0
    data = {}
    for m in sorted(ep):
        S, q, D = (np.asarray(a, float) for a in ep[m])
        if q.size == 0:
            continue
        if q.size > max_ep:
            sel = rng.choice(q.size, max_ep, replace=False)
            S, q, D = S[sel], q[sel], D[sel]
        data[int(m)] = (S, q, D)
    if not data:
        raise ValueError("no episodes")
    w = {m: 1.0 for m in data} if weights is None else {m: float(weights.get(m, 0.0)) for m in data}
    tot = sum(w.values())
    w = {m: v / tot for m, v in w.items()}

    def parts(th):
        return {m: loo_loss(q - rule_kernel(S, D, th, scale), tau) for m, (S, q, D) in data.items()}

    def obj(th):
        if not _in_box(th):
            return 1e9
        val = sum(w[m] * pr[0] for m, pr in parts(th).items())
        return float(val) if np.isfinite(val) else 1e9

    base = tuple(float(t) for t in start[:4])
    th0 = base + (LL_BOUNDS[1], 1.0)                                  # the unweighted member
    v0 = obj(th0)
    grid = sorted((obj(base + (ll, rho)), base + (ll, rho)) for ll in GRID_LL for rho in GRID_RHO)
    best = (v0, np.array(th0))
    for val, th in grid[:2]:
        free = [0] + ([1] if free_center else []) + [2, 3, 4] + ([5] if free_floor else [])
        x0 = np.array(th, float)

        def f(x, x0=x0, free=free):
            full = x0.copy()
            full[free] = x
            return obj(full)

        # explicit initial simplex: the default of scipy moves a coordinate that starts at zero by 0.00025 only,
        # so the range and the floor (and c) would stay at their grid values
        steps = np.where(x0 + STEPS <= UPPER, STEPS, -STEPS)[free]
        simplex = np.vstack([x0[free]] + [x0[free] + np.eye(len(free))[i] * steps[i] for i in range(len(free))])
        res = minimize(f, x0[free], method="Nelder-Mead",
                       options=dict(initial_simplex=simplex, xatol=2e-3, fatol=1e-9, maxiter=maxiter))
        full = x0.copy()
        full[free] = res.x
        cand = (float(res.fun), full) if res.fun < val else (float(val), x0)
        if cand[0] < best[0]:
            best = cand
    pr = parts(best[1])
    return KernelRule(float(tau), scale, tuple(float(t) for t in best[1]), {m: v[1] for m, v in pr.items()},
                      {m: v[0] for m, v in pr.items()}, float(best[0]), float(v0))
