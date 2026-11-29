"""Candidate new results for the check-loss (ALD) family as a few-shot learner. Own code + project posterior.

R1  Range lemma: for every data set, mode and mean lie in [mu_n, mu_0] = [-n(1-tau)h, n tau h], h = s2/sigma.
R2  Who gets the influence: share of sum_i dM/dr_i carried by each order statistic (Gaussian location model).
R3  Best-in-family risk: in the Gaussian mixed model, optimize ALL parameters of the ALD posterior-mean family
    (location, sigma, s2, offset) for m-shot pinball risk, and compare with the Bayes rule (BLUP + offset).

Usage: python theory_new.py <code dir>
"""
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

sys.path.insert(0, sys.argv[1])
from teb.core import check_loss, posterior  # noqa: E402

rng = np.random.default_rng(2027)


def pm(R, tau, sigma, s2):
    out = np.empty(R.shape[0])
    step = max(1, 2_000_000 // (R.shape[1] + 1))
    for i in range(0, R.shape[0], step):
        out[i:i + step] = posterior(R[i:i + step], tau, sigma, s2)["M"]
    return out


# ----------------------------------------------------------------------------------------- R1
print("=" * 100)
print("R1. Range lemma: mu_n < M(r) < mu_0 and mu_n <= mode <= mu_0 for all r  (mu_n = -n(1-tau)h, mu_0 = n tau h)")
viol = 0
tight_lo, tight_hi = np.inf, np.inf
for _ in range(4000):
    n = int(rng.integers(1, 9)); tau = float(rng.choice([0.05, 0.1, 0.5, 0.9, 0.95, 0.99]))
    sigma = float(np.exp(rng.uniform(-2.5, 1))); s2 = float(np.exp(rng.uniform(-2, 1.5)))
    h = s2 / sigma
    lo, hi = -n * (1 - tau) * h, n * tau * h
    R = rng.normal(0, 1, (1, n)) * rng.choice([0.5, 3, 30]) + rng.choice([-50, -5, 0, 5, 50])
    po = posterior(R, tau, sigma, s2)
    viol += not (lo - 1e-9 < po["M"][0] < hi + 1e-9) or not (lo - 1e-9 <= po["mode"][0] <= hi + 1e-9)
    tight_lo = min(tight_lo, (po["M"][0] - lo) / h); tight_hi = min(tight_hi, (hi - po["M"][0]) / h)
print(f"   violations in 4000 random cases (including residuals 50 units away): {viol}; "
      f"closest approach to the bounds (in units of h): {tight_lo:.2e}, {tight_hi:.2e}")
print("   Floor of a 1-shot learner in units of the random-effect sd s:  (1-tau) h / (c s) = (1-tau) s / (c sigma)")
for tau, sigma, s2, c, lab in [(0.95, 0.0186, 0.219, 1.0, "Airbnb proxy, EB (c=1)"), (0.95, 0.0186, 0.219, 2.0, "Airbnb proxy, c=2"),
                               (0.05, 0.0180, 0.107, 2.0, "Airbnb proxy tau=.05, c=2 (ceiling)"),
                               (0.95, 0.074, 1.2, 1.0, "simulation, EB"), (0.95, 0.074, 1.2, 3.9, "simulation, TEB c=3.9")]:
    h = s2 / (c * sigma); s = np.sqrt(s2)
    lo, hi = (1 - tau) * h / s, tau * h / s
    side = "down" if tau > 0.5 else "up"
    print(f"   {lab:38s}: can move {min(lo, hi):5.2f} sd {side}, {max(lo, hi):6.2f} sd the other way (per observation)")

# ----------------------------------------------------------------------------------------- R2
print("=" * 100)
print("R2. Share of the total influence sum_i dM/dr_i received by each order statistic (Gaussian location model,")
print("    residuals r = v + e - z_tau, v ~ N(0,1), e ~ N(0,1)); scale sigma = c * 0.074, s2 = 1.2")
for tau in (0.95, 0.5):
    z = norm.ppf(tau)
    for n in (3, 5, 10):
        for c in (1.0, 4.0):
            B = 4000
            R = np.sort(rng.normal(0, 1, (B, 1)) + rng.normal(0, 1, (B, n)) - z, axis=1)
            sig = c * (0.074 if tau != 0.5 else 0.37)
            g = np.zeros((B, n)); eps = 1e-4
            for j in range(n):
                Rp, Rm = R.copy(), R.copy(); Rp[:, j] += eps; Rm[:, j] -= eps
                g[:, j] = (pm(Rp, tau, sig, 1.2) - pm(Rm, tau, sig, 1.2)) / (2 * eps)
            share = g.mean(axis=0) / g.sum(axis=1).mean()
            print(f"   tau={tau} n={n:2d} c={c}: total={g.sum(axis=1).mean():.2f} | shares (smallest..largest): "
                  + " ".join(f"{v:.2f}" for v in share))

# ----------------------------------------------------------------------------------------- R3
print("=" * 100)
print("R3. Gaussian mixed model y = v + e, v ~ N(0, sv^2), e ~ N(0,1). m-shot excess pinball risk (vs knowing v), x100.")
print("    Bayes = shrunken mean + offset. ALD* = posterior mean with ALL of (location, sigma, s2) optimized + offset.")
print("    OS* = best single order statistic + offset.  pooled = ignore the group.")


def excess(pred, ynew, v, tau):
    return 100 * np.mean(check_loss(ynew - pred, tau) - check_loss(ynew - (v + norm.ppf(tau)), tau))


def with_offset(stat, ynew, tau):
    return stat + np.quantile(ynew - stat, tau)


for sv in (1.0,):
    for tau in (0.5, 0.9, 0.95, 0.99):
        for m in (1, 2, 3, 5, 10):
            B = 60000
            v = rng.normal(0, sv, B); Y = v[:, None] + rng.normal(0, 1, (B, m)); ynew = v + rng.normal(0, 1, B)
            w = m * sv ** 2 / (1 + m * sv ** 2)
            bayes = excess(with_offset(w * Y.mean(axis=1), ynew, tau), ynew, v, tau)
            pooled = excess(np.full(B, np.quantile(ynew, tau)), ynew, v, tau)
            Ys = np.sort(Y, axis=1)
            os_best = min(excess(with_offset(Ys[:, j], ynew, tau), ynew, v, tau) for j in range(m))

            def obj(th):
                b0, ls, ls2 = th
                M = pm(Y - b0, tau, np.exp(ls), np.exp(ls2))
                return excess(with_offset(M, ynew, tau), ynew, v, tau)
            best = None
            for st in ([norm.ppf(tau), np.log(0.5), np.log(1.0)], [0.0, np.log(1.0), np.log(1.0)],
                       [norm.ppf(tau), np.log(0.1), np.log(2.0)]):
                res = minimize(obj, st, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=220))
                if best is None or res.fun < best.fun:
                    best = res
            # fresh sample to remove the optimism of tuning 3 parameters on the same draws
            v2 = rng.normal(0, sv, B); Y2 = v2[:, None] + rng.normal(0, 1, (B, m)); yn2 = v2 + rng.normal(0, 1, B)
            ald = excess(with_offset(pm(Y2 - best.x[0], tau, np.exp(best.x[1]), np.exp(best.x[2])), yn2, tau), yn2, v2, tau)
            bayes2 = excess(with_offset(w * Y2.mean(axis=1), yn2, tau), yn2, v2, tau)
            print(f"   sv={sv} tau={tau:<4} m={m:2d}: pooled {pooled:6.2f} | Bayes {bayes2:5.2f} | ALD* {ald:5.2f} ({100 * (ald / bayes2 - 1):+4.0f}%) "
                  f"| OS* {os_best:5.2f} ({100 * (os_best / bayes - 1):+4.0f}%) | ALD* params: loc={best.x[0]:+.2f} sigma={np.exp(best.x[1]):.3f} s2={np.exp(best.x[2]):.2f}",
                  flush=True)
