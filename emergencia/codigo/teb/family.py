"""The ALD-Gaussian posterior mean as a family of few-shot quantile rules, trained by leave-one-out pinball loss.

For a support of m residuals r = (r_1, ..., r_m) the family contains two branches.

  posterior branch   g(r) = b + M(r - b; s / kappa, s^2) - M(0_m; s / kappa, s^2)
                     with M the exact posterior mean of teb.core. Subtracting the value at a support equal to b
                     ("centered rule") removes the constant s * m_0(kappa, m), which diverges as s grows.
                     theta = (b, log s, log kappa), b and s in units of `scale` (the sd of the residuals).
  linear branch      g(r) = lambda_m * mean(r),  lambda_m = m gamma / (1 + m gamma)
                     the exact limit s -> infinity of the posterior branch (Theorem "two ends" of the v0.5
                     note): the shrunken mean of a Gaussian mixed model. theta = (log gamma,).

sigma -> 0 in the posterior branch gives the order statistic, so the family runs from the order statistic to
the shrunken mean, with hockey-stick rules in between. For each class of support sizes the member is chosen by
minimizing the leave-one-out pinball loss with a free offset ("episodic" training), not by marginal likelihood.

Status: `rule_posterior` and the grid + Nelder-Mead search were run in the exploration of 29 Nov 2026
(prototypes/codigo/fslib.py). The linear branch, the profile in b and the explicit initial simplex are new
in this file and have not been executed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .core import posterior
from .stats import check_loss

# classes of support sizes; one rule per class
SIZE_CLASSES = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 10 ** 9))

# box of the posterior branch (log s and b in units of `scale`). Inside this box kappa * m <= ~2700 for m <= 30,
# where the closed form of teb.core is accurate to ~1e-4 of the residual scale; beyond log s = 3.5 the rule is
# within O(1/s) of the linear branch, which is evaluated exactly.
LS_BOUNDS = (-3.0, 3.5)
LK_BOUNDS = (-5.0, 4.5)
B_BOUND = 10.0
GRID_LS = (-1.5, -0.5, 0.5, 1.5, 2.5, 3.5)
GRID_LK = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5)
GRID_LG = np.linspace(-7.0, 7.0, 29)            # log gamma of the linear branch
PARSIMONY = 1e-3                                # the linear rule wins ties up to this relative margin


def class_of(m: int) -> int:
    for j, (lo, hi) in enumerate(SIZE_CLASSES):
        if lo <= m <= hi:
            return j
    raise ValueError(f"no size class for support size {m}")


def post_mean(R, tau, sigma, s2, max_elems=3_000_000):
    """Exact posterior mean for a (B, m) matrix of residuals, in chunks."""
    R = np.atleast_2d(np.asarray(R, float))
    if R.shape[1] == 0:
        return np.zeros(R.shape[0])
    out = np.empty(R.shape[0])
    step = max(1, max_elems // (R.shape[1] + 1))
    for i in range(0, R.shape[0], step):
        out[i:i + step] = posterior(R[i:i + step], tau, sigma, s2)["M"]
    return out


def post_mode(R, tau, sigma, s2):
    """Exact posterior mode: the median of the m residuals and the m + 1 centers (Lemma A.1 of v0.4)."""
    R = np.atleast_2d(np.asarray(R, float))
    m = R.shape[1]
    mu = (s2 / sigma) * (m * tau - np.arange(m + 1))
    return np.median(np.concatenate([R, np.broadcast_to(mu, (R.shape[0], m + 1))], axis=1), axis=1)


def rule_posterior(R, tau, theta, scale):
    """Centered member of the posterior branch; theta = (b, log s, log kappa)."""
    b, ls, lk = (float(t) for t in theta)
    s = np.exp(ls) * scale
    sigma = s / np.exp(lk)
    R = np.atleast_2d(np.asarray(R, float))
    zero = post_mean(np.zeros((1, R.shape[1])), tau, sigma, s * s)[0]
    return b * scale + post_mean(R - b * scale, tau, sigma, s * s) - zero


def rule_linear(R, log_gamma):
    """Shrunken mean with weight m gamma / (1 + m gamma)."""
    R = np.atleast_2d(np.asarray(R, float))
    m = R.shape[1]
    g = float(np.exp(log_gamma))
    return (m * g / (1.0 + m * g)) * R.mean(axis=1)


def loo_loss(e, tau):
    """Pinball loss of the errors e after the best common offset; returns (loss, offset)."""
    e = np.asarray(e, float)
    d = float(np.quantile(e, tau))
    return float(np.mean(check_loss(e - d, tau))), d


def teb_start(scale, sigma, s2, c=1.0):
    """The TEB member of v0.4 (EB scales, temperature c) written as a point of the posterior branch. Used as a
    start of the search, so that the trained rule is never worse than TEB on the training episodes."""
    s = float(np.sqrt(s2))
    return (0.0, float(np.log(s / scale)), float(np.log(s / (c * sigma))))


@dataclass
class ClassRule:
    kind: str                      # "posterior" or "linear"
    theta: Tuple[float, ...]       # (b, log s, log kappa) or (log gamma,)
    delta: float                   # offset trained with the rule (tau-quantile of its leave-one-out errors)
    loss: float                    # leave-one-out pinball loss of the chosen member
    loss_posterior: float          # best loss within the posterior branch
    loss_linear: float             # best loss within the linear branch
    n_episodes: int

    def as_dict(self):
        return dict(kind=self.kind, theta=[float(t) for t in self.theta], delta=float(self.delta),
                    loss=float(self.loss), loss_posterior=float(self.loss_posterior),
                    loss_linear=float(self.loss_linear), n_episodes=int(self.n_episodes))


def train_class(data, tau, scale, starts=(), maxiter=70, top=2) -> Optional[ClassRule]:
    """Choose the member of the family for one class of support sizes.

    data: list of (S, q) with S a (E, m) matrix of support residuals and q the (E,) query residuals; supports
    of different sizes of the same class come as separate entries. The criterion is the pinball loss of
    q - g(S) after the best common offset."""
    data = [(np.asarray(S, float), np.asarray(q, float)) for S, q in data if len(q) > 0]
    if not data:
        return None
    n_ep = int(sum(q.size for _, q in data))

    def errors_post(theta):
        return np.concatenate([q - rule_posterior(S, tau, theta, scale) for S, q in data])

    def obj_post(theta):
        b, ls, lk = theta
        if not (LS_BOUNDS[0] <= ls <= LS_BOUNDS[1] and LK_BOUNDS[0] <= lk <= LK_BOUNDS[1] and abs(b) <= B_BOUND):
            return 1e9
        return loo_loss(errors_post(theta), tau)[0]

    # ---- posterior branch: coarse grid at b = 0, then a profile in b and a local search from the best points
    grid = sorted((obj_post((0.0, a, k)), a, k) for a in GRID_LS for k in GRID_LK)
    best_val, best_theta = float(grid[0][0]), np.array([0.0, grid[0][1], grid[0][2]])
    cands = [np.array([0.0, a, k]) for _, a, k in grid[:top]]
    for st in starts:
        cands.append(np.array([np.clip(st[0], -B_BOUND, B_BOUND), np.clip(st[1], *LS_BOUNDS),
                               np.clip(st[2], *LK_BOUNDS)], float))
    for st in cands:
        prof = [(obj_post((b, st[1], st[2])), b) for b in (st[0] - 1.0, st[0] - 0.4, st[0], st[0] + 0.4, st[0] + 1.0)]
        st = np.array([min(prof)[1], st[1], st[2]])
        d_b = 0.4 if st[0] + 0.4 <= B_BOUND else -0.4
        d_s = 0.5 if st[1] + 0.5 <= LS_BOUNDS[1] else -0.5
        d_k = 0.5 if st[2] + 0.5 <= LK_BOUNDS[1] else -0.5
        simplex = np.array([st, st + np.array([d_b, 0.0, 0.0]), st + np.array([0.0, d_s, 0.0]),
                            st + np.array([0.0, 0.0, d_k])])
        res = minimize(obj_post, st, method="Nelder-Mead",
                       options=dict(initial_simplex=simplex, xatol=5e-3, fatol=1e-8, maxiter=maxiter))
        if res.fun < best_val:
            best_val, best_theta = float(res.fun), np.array(res.x, float)

    # ---- linear branch: one parameter
    def errors_lin(lg):
        return np.concatenate([q - rule_linear(S, lg) for S, q in data])

    def obj_lin(lg):
        return loo_loss(errors_lin(lg), tau)[0]

    vals = np.array([obj_lin(v) for v in GRID_LG])
    j = int(np.argmin(vals))
    lo, hi = float(GRID_LG[max(j - 1, 0)]), float(GRID_LG[min(j + 1, GRID_LG.size - 1)])
    lin_val, lin_lg = float(vals[j]), float(GRID_LG[j])
    if hi > lo:
        res = minimize_scalar(obj_lin, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-3))
        if res.fun < lin_val:
            lin_val, lin_lg = float(res.fun), float(res.x)

    if lin_val <= best_val * (1.0 + PARSIMONY):
        loss, delta = loo_loss(errors_lin(lin_lg), tau)
        return ClassRule("linear", (lin_lg,), delta, loss, best_val, lin_val, n_ep)
    loss, delta = loo_loss(errors_post(best_theta), tau)
    return ClassRule("posterior", tuple(float(t) for t in best_theta), delta, loss, best_val, lin_val, n_ep)


@dataclass
class FamilyRule:
    """One trained rule per class of support sizes."""
    tau: float
    scale: float
    rules: Dict[int, ClassRule]

    def class_for(self, m: int) -> int:
        """Class of support size m; if that class was not trained, the nearest trained class."""
        j = class_of(m)
        if j in self.rules:
            return j
        if not self.rules:
            raise KeyError("the family has no trained class")
        return min(self.rules, key=lambda k: abs(k - j))

    def predict(self, R, intercept=True):
        """Summary g(r) of each row of the (B, m) matrix R, plus the trained offset of the class."""
        R = np.atleast_2d(np.asarray(R, float))
        cr = self.rules[self.class_for(R.shape[1])]
        if cr.kind == "linear":
            out = rule_linear(R, cr.theta[0])
        else:
            out = rule_posterior(R, self.tau, cr.theta, self.scale)
        return out + (cr.delta if intercept else 0.0)

    def loss(self, m: int) -> float:
        return self.rules[self.class_for(m)].loss

    def describe(self):
        return {int(j): cr.as_dict() for j, cr in self.rules.items()}


def train_family(ep, tau, scale, starts: Sequence = (), max_ep=6000, rng=None, maxiter=70) -> FamilyRule:
    """ep: dict m -> (S, q) with S the (E, m) support residuals and q the (E,) query residuals.
    Episodes of each class are subsampled to at most max_ep before the search."""
    rng = np.random.default_rng(0) if rng is None else rng
    scale = float(scale) if scale > 0 else 1.0
    rules = {}
    for j, (lo, hi) in enumerate(SIZE_CLASSES):
        data = [(np.asarray(ep[m][0], float), np.asarray(ep[m][1], float)) for m in sorted(ep) if lo <= m <= hi]
        tot = sum(q.size for _, q in data)
        if tot == 0:
            continue
        if tot > max_ep:
            sub = []
            for S, q in data:
                keep = rng.random(q.size) < max_ep / tot
                if keep.any():
                    sub.append((S[keep], q[keep]))
            data = sub
        cr = train_class(data, tau, scale, starts=starts, maxiter=maxiter)
        if cr is not None:
            rules[j] = cr
    return FamilyRule(tau=float(tau), scale=scale, rules=rules)
