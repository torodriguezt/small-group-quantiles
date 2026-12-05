"""Simulation designs.

Common structure (Section 5 of v0.4): G groups; the number of training rows of a group is 1, 2, 3, 5, 10 or 30
with probabilities 0.15, 0.25, 0.20, 0.20, 0.12, 0.08; every group has `ntest` further rows for testing;
    y = 1 + 2 x + v_g + scale * e,     x ~ U(0, 2),    v_g ~ N(0, 1).

  normal               e ~ N(0, 1)
  skewed_het           e standardized Gamma(2, 1), scale = 1 + x / 2
  group_scale          e ~ N(0, 1), scale = exp(w_g), w_g ~ N(0, 0.5^2)
  t3                   e standardized t with 3 degrees of freedom
  informative          normal, with v_g shifted by -0.15 (log n_g - mean log n_g): group size carries information,
                       with the magnitude seen on the Airbnb proxy
  informative_strong   the same with slope -0.5
  locscale             location and scale effects with a contaminated lower tail:
                       scale = exp(w_g), e ~ 0.9 N(0, 1) + 0.1 N(-2.5, 1.5^2)
  het_strong           strong heteroscedasticity in the group and in the covariate (added 30 Nov 2026):
                       e ~ N(0, 1), scale = exp(2 w_g) (0.5 + x), so the log-scale of a group is N(0, 1) and the
                       scale changes by a factor of five along x

  skew_effects         skewed group effects (added 1 Dec 2026): v_g = Exp(1) - 1, mean zero and variance one,
                       obtained from the same normal draw by the quantile transform; e ~ N(0, 1)
  small_var            little to learn from the group (added 1 Dec 2026): v_g ~ N(0, 0.3^2), e ~ N(0, 1), so the
                       variance of the effects is 9% of that of the errors

The first four designs draw their random numbers in the same order as bench_sim.simulate of v0.4, so a seed
gives the same data as there. The true conditional quantile given the group is returned in "q".
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import brentq

SIZES = np.array([1, 2, 3, 5, 10, 30])
PROBS = np.array([0.15, 0.25, 0.20, 0.20, 0.12, 0.08])
# new designs go at the end: the seed of a run depends on the position of its design (run_sim.py)
DESIGNS = ("normal", "skewed_het", "group_scale", "t3", "informative", "informative_strong", "locscale", "het_strong",
           "skew_effects", "small_var")
NORMAL_ERRORS = ("normal", "group_scale", "informative", "informative_strong", "het_strong", "skew_effects", "small_var")
CONTAM = dict(p=0.10, mean=-2.5, sd=1.5)
INFORMATIVE_SLOPE = dict(informative=-0.15, informative_strong=-0.5)


def _mix_cdf(x):
    return (1 - CONTAM["p"]) * stats.norm.cdf(x) + CONTAM["p"] * stats.norm.cdf((x - CONTAM["mean"]) / CONTAM["sd"])


def err_quantile(design, tau):
    """tau-quantile of the error term e of the design."""
    if design in NORMAL_ERRORS:
        return float(stats.norm.ppf(tau))
    if design == "skewed_het":
        return float((stats.gamma.ppf(tau, 2) - 2) / np.sqrt(2))
    if design == "t3":
        return float(stats.t.ppf(tau, 3) / np.sqrt(3))
    if design == "locscale":
        return float(brentq(lambda x: _mix_cdf(x) - tau, -40.0, 40.0, xtol=1e-12))
    raise ValueError(design)


def draw_err(design, rng, size):
    if design in NORMAL_ERRORS:
        return rng.standard_normal(size)
    if design == "skewed_het":
        return (rng.gamma(2.0, 1.0, size) - 2) / np.sqrt(2)
    if design == "t3":
        return rng.standard_t(3, size) / np.sqrt(3)
    if design == "locscale":
        z = rng.standard_normal(size)
        bad = rng.random(size) < CONTAM["p"]
        return np.where(bad, CONTAM["mean"] + CONTAM["sd"] * z, z)
    raise ValueError(design)


def simulate(design, tau, G=2000, ntest=20, seed=0, n_g=None):
    """Returns dict(y, X, gid, is_test, q, n_g): X has the intercept and x; n_g is the number of training rows
    of each group; q is the true tau-quantile of every row given its group.
    n_g (6 Dec 2026, run_sim_by_m.py): the numbers of training rows, given instead of drawn (G is then len(n_g));
    with n_g=None the draws are those of before, number for number."""
    if design not in DESIGNS:
        raise ValueError(f"unknown design {design}; choose one of {DESIGNS}")
    rng = np.random.default_rng(seed)
    if n_g is None:
        n_g = rng.choice(SIZES, size=G, p=PROBS)
    else:
        n_g = np.asarray(n_g, dtype=int)
        G = n_g.size
    v = rng.standard_normal(G)
    w = rng.normal(0, 0.5, G)
    gid = np.repeat(np.arange(G), n_g + ntest)
    is_test = np.concatenate([np.r_[np.zeros(n), np.ones(ntest)] for n in n_g]).astype(bool)
    x = rng.uniform(0, 2, gid.size)
    e = draw_err(design, rng, gid.size)
    if design == "skewed_het":
        sc = 1 + x / 2
    elif design in ("group_scale", "locscale"):
        sc = np.exp(w)[gid]
    elif design == "het_strong":
        sc = np.exp(2 * w)[gid] * (0.5 + x)
    else:
        sc = np.ones(gid.size)
    if design == "skew_effects":                 # same draw, no extra random numbers: Exp(1) - 1 by its quantiles
        v = -np.log(stats.norm.sf(v)) - 1.0
    elif design == "small_var":
        v = 0.3 * v
    if design in INFORMATIVE_SLOPE:
        ln = np.log(n_g)
        v = v + INFORMATIVE_SLOPE[design] * (ln - ln.mean())
    loc = 1 + 2 * x + v[gid]
    y = loc + sc * e
    q = loc + sc * err_quantile(design, tau)
    X = np.column_stack([np.ones(gid.size), x])
    return dict(y=y, X=X, gid=gid, is_test=is_test, q=q, n_g=n_g)
