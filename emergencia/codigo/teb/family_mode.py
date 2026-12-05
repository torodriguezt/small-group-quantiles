"""The family of posterior modes, trained by the criterion of the paper (6 Dec 2026, Tomas: "ablacion de la familia de
modas entrenada con (3)"; (3) is eq:train of v0.8, the leave-one-out pinball loss of the episodes with the best
offset of each support size, averaged over the sizes).

The mode of the density proportional to exp{-(kappa / s) sum_i rho_p(r_i - u)} phi(u; 0, s^2), the density whose mean
is the member M_p(r; s, kappa) of eq:family, minimizes (kappa / s) sum_i rho_p(r_i - u) + u^2 / (2 s^2). Its
subgradient condition is u = c (p m - #{r_i < u}) with c = s kappa, so the mode is the median of the m residuals and
the m + 1 centers c (p m - k), k = 0, ..., m (teb.family.post_mode with sigma = 1 and s2 = c; Lemma A.1 of v0.4, which
holds for any real p). The mode depends on the two scales only through c, so the family of modes has two parameters,
the shape p and c > 0, and its member is

    g(r) = mode_p(r; c) - mode_p(0; c),

eq:family with the mode in place of the mean. As c -> infinity it tends to the order statistic r_(ceil(p m)) (the
same end as the family of means, Theorem two-ends (a)); as c -> 0 to the constant 0 (the pooled predictor). With one
observation it is the clipped identity clip(r, c (p - 1), c p) - clip(0, c (p - 1), c p): slope 0 or 1, never in
between. It has no linear end: the shrunken mean is not a member.

Training (train_mode): the criterion of teb.family_one.train_one over a grid of (p, log c), c in units of `scale`,
then Nelder-Mead from its best points. path "p": the shape is free in teb.family_one.P_BOUNDS; path "tau": p = tau,
the mode of the working model at the level with its one scale trained. There is no linear branch (the ablation
replaces the mean by the mode and changes nothing else).

Status: written on 6 Dec 2026; tests/test_family_mode.py (synthetic).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .family import LK_BOUNDS, LS_BOUNDS, loo_loss, post_mode
from .family_one import GRID_P, P_BOUNDS

PATHS = ("p", "tau")
LC_BOUNDS = (LS_BOUNDS[0] + LK_BOUNDS[0], LS_BOUNDS[1] + LK_BOUNDS[1])   # log c = log s + log kappa
GRID_LC = (-7.0, -3.0, -2.0, -1.0, -0.25, 0.5, 1.25, 2.0, 3.0, 4.5, 7.5)   # -7 and 7.5: near the two ends


def rule_mode(R, p, log_c, scale=1.0):
    """Centered member of shape p: mode_p(R; c) - mode_p(0; c), c = exp(log_c) scale, for a (B, m) matrix R."""
    R = np.atleast_2d(np.asarray(R, float))
    if R.shape[1] == 0:
        return np.zeros(R.shape[0])
    c = float(np.exp(log_c)) * scale
    zero = post_mode(np.zeros((1, R.shape[1])), p, 1.0, c)[0]
    return post_mode(R, p, 1.0, c) - zero


@dataclass
class ModeRule:
    """A trained member of the family of modes for every support size, with one trained offset per size."""
    tau: float
    scale: float
    path: str                                   # "p" (shape free) or "tau" (p = tau)
    theta: Tuple[float, float]                  # (p, log c), c in units of scale
    offsets: Dict[int, float]
    loss_by_m: Dict[int, float]
    criterion: float
    weights: Dict[int, float] = field(default_factory=dict)
    n_episodes: Dict[int, int] = field(default_factory=dict)
    kind: str = "mode"

    def shape(self, m: int = 1) -> float:
        return float(self.theta[0])

    def summary(self, R):
        return rule_mode(R, self.theta[0], self.theta[1], self.scale)

    def offset(self, m: int) -> float:
        if not self.offsets:
            return 0.0
        return self.offsets[m] if m in self.offsets else self.offsets[min(self.offsets, key=lambda j: abs(j - m))]

    def predict(self, R, intercept=True):
        R = np.atleast_2d(np.asarray(R, float))
        return self.summary(R) + (self.offset(R.shape[1]) if intercept else 0.0)

    def describe(self):
        return dict(kind=self.kind, path=self.path, theta=[float(t) for t in self.theta], tau=float(self.tau),
                    scale=float(self.scale), c=float(np.exp(self.theta[1]) * self.scale), criterion=float(self.criterion),
                    offsets={int(m): float(v) for m, v in self.offsets.items()},
                    loss_by_m={int(m): float(v) for m, v in self.loss_by_m.items()},
                    weights={int(m): float(v) for m, v in self.weights.items()},
                    n_episodes={int(m): int(v) for m, v in self.n_episodes.items()})


def _in_box(p, lc) -> bool:
    return P_BOUNDS[0] <= p <= P_BOUNDS[1] and LC_BOUNDS[0] <= lc <= LC_BOUNDS[1]


def train_mode(ep, tau, scale, path: str = "p", weights: Optional[Dict[int, float]] = None, starts: Sequence = (),
               max_ep: int = 6000, rng=None, n_starts: int = 4, maxiter: int = 240) -> ModeRule:
    """Train one member of the family of modes for all the support sizes in `ep` (dict m -> (S, q), as
    teb.family_one.train_one) by the criterion (3). `starts`: extra (p, log c) starting points."""
    if path not in PATHS:
        raise ValueError(f"unknown path {path!r}; use one of {PATHS}")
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

    def crit(p, lc):
        parts = {m: loo_loss(q - rule_mode(S, p, lc, scale), tau) for m, (S, q) in data.items()}
        return float(sum(w[m] * parts[m][0] for m in parts)), parts

    def full(th):                                         # (p, log c) from the free coordinates of the path
        return (float(th[0]), float(th[1])) if path == "p" else (float(tau), float(th[0]))

    def obj(th):
        p, lc = full(th)
        if not _in_box(p, lc):
            return 1e9
        val = crit(p, lc)[0]
        return val if np.isfinite(val) else 1e9

    if path == "p":
        pts = [(p, lc) for p in sorted(set(GRID_P) | {float(tau)}) for lc in GRID_LC]
    else:
        pts = [(lc,) for lc in GRID_LC]
    grid = sorted((obj(np.array(pt, float)), pt) for pt in pts)
    cands = [np.array(g[1], float) for g in grid[:n_starts]]
    for st in starts:
        st = np.asarray(st, float)
        st = st if path == "p" else st[-1:]
        if st.size == (2 if path == "p" else 1) and _in_box(*full(st)):
            cands.append(st)
    best = (float(grid[0][0]), np.array(grid[0][1], float))
    for st in cands:
        res = minimize(obj, st, method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1e-9, maxiter=maxiter))
        if res.fun < best[0]:
            best = (float(res.fun), np.array(res.x, float))
    p, lc = full(best[1])
    val, parts = crit(p, lc)
    return ModeRule(float(tau), scale, path, (p, lc), {m: v[1] for m, v in parts.items()},
                    {m: v[0] for m, v in parts.items()}, val, w, {m: int(q.size) for m, (S, q) in data.items()})
