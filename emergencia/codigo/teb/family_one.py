"""One rule for every support size (v0.6): the ALD-Gaussian posterior mean with a free shape.

Center-shape duality (Theorem 4.1 of v0.6). For a support r of m residuals and h = s^2 / sigma,

    b + M_tau(r - b; sigma, s^2) = M_p(r; sigma, s^2),        p = tau + b / (m h),

where M_p is the posterior mean under the working loss rho_p(x) = x (p - 1{x < 0}) with ANY real p. So the family
of teb.family does not depend on the level, and its third parameter is the asymmetry of the working loss, the
"shape" p. As sigma -> 0 a member with p in ((j-1)/m, j/m) tends to the j-th order statistic of the support; as
s -> infinity with kappa = s / sigma fixed it tends to a shrunken mean.

A rule for all support sizes is a path m -> p_m together with two scales:

    path "pc"   p_m = p + c / m      one working model for every size: ALD of shape p and scale s / kappa, group
                                     effect with prior N(c s kappa, s^2). p is the order statistic the rule follows
                                     as the support grows; c shifts its rank at every size (the mode locks onto
                                     r_(ceil(p m + c))).                         (4 numbers; the default until 3 Dec 2026)
    path "p"    p_m = p              the same with c = 0                          (3 numbers; the default since 3 Dec 2026)
    path "c"    p_m = tau + c / m    the same with p = tau, the family of v0.5 with one center for all sizes
                                                                                           (3 numbers; ablation)

Why three (3 Dec 2026): in the simulation (experiments/run_sim_v06.py, ten designs, four levels, 20 replicates)
"p" and "pc" tie in every design (largest difference 0.03 in excess loss x100), and on the real data (72 cells,
three fold assignments) "pc" is ahead by 0.05 points on average (17 cells better, 10 worse). "c" (p = tau) loses in
the skewed and heavy-tailed designs, so the parameter that goes is c, not p. Every comparator of the oracle inequality
(order statistics of each size, posterior mode, tempered EB, shrunken mean) has c = 0.

Why four, before: in the population-level comparison of exploracion_v06/codigo/e5_global.py (eight designs, three levels,
sizes 1 to 10; excess risk over per-size training, averaged over the sizes), "c" loses up to 1.2-1.75% with
heavy-tailed or skewed errors, "p" loses 0.45-0.7% with scale heterogeneity or skewed errors, and "pc" stays below
0.25% in seven designs. In the eighth (skewed group effects) all three lose 0.4-0.8%, and up to 3.3% with one
support row: the best rule for one row and for several differ in their scales, which no single member can follow.

    posterior branch   g(r) = M_{p_m}(r; s / kappa, s^2) - M_{p_m}(0; s / kappa, s^2)
                       theta = (shape parameters, log s, log kappa), s in units of `scale`
    linear branch      g(r) = (m gamma / (1 + m gamma)) mean(r), one variance ratio gamma for all sizes
                       (the shrunken mean of a Gaussian mixed model)

Training: the criterion is the weighted average over the support sizes of the leave-one-out pinball loss of
q - g(S) with the best offset OF EACH SIZE (equal weights by default). The search covers the shape, which a search
started at the level misses (teb.family starts at b = 0, that is, p = tau): a coarse grid over (shape, log s,
log kappa) followed by Nelder-Mead from its best points.

Status: written on 29 Nov 2026. The rule and the search follow exploracion_v06/codigo/{e4_coherent,e5_global}.py,
which were run; tests/test_family_one.py was run on the same day. Nothing here changes teb.family.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .family import GRID_LG, LK_BOUNDS, LS_BOUNDS, PARSIMONY, loo_loss, post_mean, rule_linear

PATHS = ("p", "c", "pc")
DEFAULT_PATH = "p"                # three parameters (p, s, kappa); "pc" adds c (see the module docstring)
P_BOUNDS = (-1.0, 2.0)          # shapes outside [0, 1] are legitimate members (both bends on one side of zero)
C_BOUND = 6.0                   # |c| <= C_BOUND: the rank of the locked order statistic moves by at most six
GRID_P = (0.03, 0.15, 0.35, 0.5, 0.65, 0.85, 0.97)
GRID_C = (-3.0, -1.5, -0.6, -0.2, 0.0, 0.2, 0.6, 1.5)
GRID_LS1 = (-1.5, 0.0, 1.5, 3.0)
GRID_LK1 = (-2.0, 0.0, 1.5, 3.0, 4.0)


def n_shape(path: str) -> int:
    if path not in PATHS:
        raise ValueError(f"unknown path {path!r}; use one of {PATHS}")
    return 2 if path == "pc" else 1


def shape_at(path: str, sh: Sequence[float], tau: float, m: int) -> float:
    """Shape p_m of the member at support size m."""
    if path == "p":
        return float(sh[0])
    if path == "c":
        return float(tau) + float(sh[0]) / m
    return float(sh[0]) + float(sh[1]) / m


def rule_shape(R, p, log_s, log_kappa, scale=1.0):
    """Centered member of shape p: M_p(R; s / kappa, s^2) - M_p(0; s / kappa, s^2), for a (B, m) matrix R."""
    R = np.atleast_2d(np.asarray(R, float))
    s = float(np.exp(log_s)) * scale
    sigma = s / float(np.exp(log_kappa))
    with np.errstate(invalid="ignore", divide="ignore"):       # teb.core takes the log of p (1 - p) for the likelihood
        zero = post_mean(np.zeros((1, R.shape[1])), p, sigma, s * s)[0]
        return post_mean(R, p, sigma, s * s) - zero


def center_to_shape(b, log_s, log_kappa, tau, m):
    """Shape of the member of teb.family with center b (in units of the scale) at support size m."""
    return float(tau) + float(b) / (m * np.exp(log_s + log_kappa))


def _in_box(path, theta) -> bool:
    k = n_shape(path)
    ls, lk = theta[k], theta[k + 1]
    if not (LS_BOUNDS[0] <= ls <= LS_BOUNDS[1] and LK_BOUNDS[0] <= lk <= LK_BOUNDS[1]):
        return False
    if path == "p":
        return P_BOUNDS[0] <= theta[0] <= P_BOUNDS[1]
    if path == "c":
        return abs(theta[0]) <= C_BOUND
    return P_BOUNDS[0] <= theta[0] <= P_BOUNDS[1] and abs(theta[1]) <= C_BOUND


@dataclass
class OneRule:
    """A trained rule for every support size: one member of the family and one trained offset per size."""
    tau: float
    scale: float
    kind: str                                   # "posterior" or "linear"
    path: str                                   # "p", "c" or "pc" (posterior branch)
    theta: Tuple[float, ...]                    # (shape parameters, log s, log kappa) or (log gamma,)
    offsets: Dict[int, float]                   # trained offset of each size (tau-quantile of its errors)
    loss_by_m: Dict[int, float]                 # leave-one-out pinball loss of each size with its offset
    criterion: float                            # weighted average of loss_by_m
    criterion_posterior: float
    criterion_linear: float
    weights: Dict[int, float] = field(default_factory=dict)
    n_episodes: Dict[int, int] = field(default_factory=dict)

    def shape(self, m: int) -> Optional[float]:
        if self.kind != "posterior":
            return None
        return shape_at(self.path, self.theta[:n_shape(self.path)], self.tau, m)

    def summary(self, R):
        """g(r) for each row of the (B, m) matrix R, without any offset."""
        R = np.atleast_2d(np.asarray(R, float))
        if self.kind == "linear":
            return rule_linear(R, self.theta[0])
        k = n_shape(self.path)
        return rule_shape(R, self.shape(R.shape[1]), self.theta[k], self.theta[k + 1], self.scale)

    def offset(self, m: int) -> float:
        """Trained offset of size m; for a size that was not trained, the one of the nearest trained size."""
        if not self.offsets:
            return 0.0
        return self.offsets[m] if m in self.offsets else self.offsets[min(self.offsets, key=lambda j: abs(j - m))]

    def predict(self, R, intercept=True):
        R = np.atleast_2d(np.asarray(R, float))
        return self.summary(R) + (self.offset(R.shape[1]) if intercept else 0.0)

    def describe(self):
        return dict(kind=self.kind, path=self.path, theta=[float(t) for t in self.theta], tau=float(self.tau),
                    scale=float(self.scale), criterion=float(self.criterion),
                    criterion_posterior=float(self.criterion_posterior), criterion_linear=float(self.criterion_linear),
                    offsets={int(m): float(v) for m, v in self.offsets.items()},
                    loss_by_m={int(m): float(v) for m, v in self.loss_by_m.items()},
                    shape_by_m={int(m): self.shape(m) for m in self.offsets} if self.kind == "posterior" else {},
                    weights={int(m): float(v) for m, v in self.weights.items()},
                    n_episodes={int(m): int(v) for m, v in self.n_episodes.items()})


def _nelder_mead(obj, starts, maxiter):
    best = (np.inf, None)
    for st in starts:
        st = np.asarray(st, float)
        res = minimize(obj, st, method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1e-9, maxiter=maxiter))
        if res.fun < best[0]:
            best = (float(res.fun), np.array(res.x, float))
    return best


def train_one(ep, tau, scale, path: str = DEFAULT_PATH, weights: Optional[Dict[int, float]] = None,
              starts: Sequence = (), max_ep: int = 6000, rng=None, n_starts: int = 4, maxiter: int = 240) -> OneRule:
    """Train one rule for all the support sizes in `ep`.

    ep       dict m -> (S, q): S the (E, m) support residuals and q the (E,) query residuals of size m
    scale    unit of s (the standard deviation of the support residuals)
    path     how the shape depends on the size: "p", "c" or "pc" (see the module docstring)
    weights  dict m -> weight of size m in the criterion (default: equal weights)
    starts   extra starting points of the posterior branch, in the coordinates of `path`
    """
    k = n_shape(path)
    rng = np.random.default_rng(0) if rng is None else rng
    scale = float(scale) if scale > 0 else 1.0
    data = {}
    for m in sorted(ep):
        S, q = np.asarray(ep[m][0], float), np.asarray(ep[m][1], float)
        if q.size == 0:
            continue
        if q.size > max_ep:
            sel = rng.choice(q.size, max_ep, replace=False)
            S, q = S[sel], q[sel]
        data[int(m)] = (S, q)
    if not data:
        raise ValueError("no episodes")
    w = {m: 1.0 for m in data} if weights is None else {m: float(weights.get(m, 0.0)) for m in data}
    tot = sum(w.values())
    if tot <= 0:
        raise ValueError("the weights of the trained sizes sum to zero")
    w = {m: v / tot for m, v in w.items()}

    def crit(rule_of_m):
        """Weighted criterion and its per-size parts for a function m -> summaries of the supports of size m."""
        parts = {m: loo_loss(q - rule_of_m(m, S), tau) for m, (S, q) in data.items()}
        return float(sum(w[m] * parts[m][0] for m in parts)), parts

    def obj_post(theta):
        if not _in_box(path, theta):
            return 1e9
        val, _ = crit(lambda m, S: rule_shape(S, shape_at(path, theta[:k], tau, m), theta[k], theta[k + 1], scale))
        return val if np.isfinite(val) else 1e9

    # ---- posterior branch: coarse grid over the shape and the two scales, then local searches
    if path == "p":
        shapes = [(p,) for p in sorted(set(GRID_P) | {float(tau)})]
    elif path == "c":
        shapes = [(c,) for c in GRID_C]
    else:                                        # the two three-parameter paths are faces of the four-parameter one
        shapes = [(p, 0.0) for p in sorted(set(GRID_P) | {float(tau)})] + [(float(tau), c) for c in GRID_C if c != 0.0]
    grid = sorted((obj_post(sh + (a, kk)), sh + (a, kk)) for sh in shapes for a in GRID_LS1 for kk in GRID_LK1)
    cands = [g[1] for g in grid[:n_starts]]
    for st in starts:
        st = np.asarray(st, float)
        if st.size == k + 2 and _in_box(path, st):
            cands.append(tuple(st))
    post_val, post_theta = _nelder_mead(obj_post, cands, maxiter)
    if grid[0][0] < post_val:
        post_val, post_theta = float(grid[0][0]), np.array(grid[0][1], float)

    # ---- linear branch: one variance ratio for all sizes
    def obj_lin(lg):
        return crit(lambda m, S: rule_linear(S, lg))[0]

    vals = np.array([obj_lin(v) for v in GRID_LG])
    j = int(np.argmin(vals))
    lo, hi = float(GRID_LG[max(j - 1, 0)]), float(GRID_LG[min(j + 1, GRID_LG.size - 1)])
    lin_val, lin_lg = float(vals[j]), float(GRID_LG[j])
    if hi > lo:
        res = minimize_scalar(obj_lin, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-3))
        if res.fun < lin_val:
            lin_val, lin_lg = float(res.fun), float(res.x)

    n_ep = {m: int(q.size) for m, (S, q) in data.items()}
    if lin_val <= post_val * (1.0 + PARSIMONY):
        val, parts = crit(lambda m, S: rule_linear(S, lin_lg))
        return OneRule(float(tau), scale, "linear", path, (lin_lg,), {m: p[1] for m, p in parts.items()},
                       {m: p[0] for m, p in parts.items()}, val, post_val, lin_val, w, n_ep)
    th = post_theta
    val, parts = crit(lambda m, S: rule_shape(S, shape_at(path, th[:k], tau, m), th[k], th[k + 1], scale))
    return OneRule(float(tau), scale, "posterior", path, tuple(float(t) for t in th), {m: p[1] for m, p in parts.items()},
                   {m: p[0] for m, p in parts.items()}, val, post_val, lin_val, w, n_ep)


def train_linear(ep, tau, weights: Optional[Dict[int, float]] = None, max_ep: int = 6000, rng=None) -> OneRule:
    """The linear branch alone: the shrunken mean with one variance ratio for all sizes, trained by the criterion."""
    rng = np.random.default_rng(0) if rng is None else rng
    data = {}
    for m in sorted(ep):
        S, q = np.asarray(ep[m][0], float), np.asarray(ep[m][1], float)
        if q.size > max_ep:
            sel = rng.choice(q.size, max_ep, replace=False)
            S, q = S[sel], q[sel]
        if q.size:
            data[int(m)] = (S, q)
    if not data:
        raise ValueError("no episodes")
    w = {m: 1.0 for m in data} if weights is None else {m: float(weights.get(m, 0.0)) for m in data}
    tot = sum(w.values())
    w = {m: v / tot for m, v in w.items()}

    def parts(lg):
        return {m: loo_loss(q - rule_linear(S, lg), tau) for m, (S, q) in data.items()}

    def obj(lg):
        return float(sum(w[m] * p[0] for m, p in parts(lg).items()))

    vals = np.array([obj(v) for v in GRID_LG])
    j = int(np.argmin(vals))
    lo, hi = float(GRID_LG[max(j - 1, 0)]), float(GRID_LG[min(j + 1, GRID_LG.size - 1)])
    val, lg = float(vals[j]), float(GRID_LG[j])
    if hi > lo:
        res = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-3))
        if res.fun < val:
            val, lg = float(res.fun), float(res.x)
    pr = parts(lg)
    return OneRule(float(tau), 1.0, "linear", DEFAULT_PATH, (lg,), {m: p[1] for m, p in pr.items()},
                   {m: p[0] for m, p in pr.items()}, val, float("nan"), val, w, {m: int(q.size) for m, (S, q) in data.items()})


def teb_start_one(scale, sigma, s2, tau, path: str = DEFAULT_PATH, c=1.0):
    """The TEB member (EB scales, temperature c) as a starting point in the coordinates of `path`."""
    s = float(np.sqrt(s2))
    ls, lk = float(np.log(s / scale)), float(np.log(s / (c * sigma)))
    ls, lk = float(np.clip(ls, *LS_BOUNDS)), float(np.clip(lk, *LK_BOUNDS))
    return {"p": (float(tau), ls, lk), "c": (0.0, ls, lk), "pc": (float(tau), 0.0, ls, lk)}[path]
