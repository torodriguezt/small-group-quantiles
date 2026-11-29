"""Numerical checks of the theoretical results of the v0.5 note (teorema_dos_extremos.tex).

  T1  Range lemma: -n(1-tau)h < M < n tau h, and the mode in the closed interval (h = s2 / sigma).
  T2  Shrunken-mean end: with s large and kappa = s / sigma fixed, M is linear in the sum of the residuals, with
      total weight lambda_n(kappa) = 1 - Var(T) = n kappa Cov(T, 1{T > 0}), T ~ exp{-n kappa rho_tau(-t)} phi(t).
  T3  Who gets the influence: share of sum_i dM/dr_i carried by each order statistic.
  T4  What recalibration cannot fix: in the Gaussian mixed model, m-shot excess risk of the Bayes rule, of the
      best single order statistic with its best offset, and of the posterior-mean family with all its
      hyperparameters optimized (it reaches the Bayes rule).

  python experiments/theory_checks.py                 (T4 takes about twenty minutes; --fast skips it)

Status: T1-T4 reproduce scripts that were run on 29 Nov 2026 (theory_new.py, linear_limit.py, lambda_check.py of
prototypes/codigo); T4 was run there for tau = 0.5 and 0.9 only. This merged version has not been executed.
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import norm  # noqa: E402

from teb.core import posterior  # noqa: E402
from teb.family import post_mean  # noqa: E402
from teb.stats import check_loss  # noqa: E402


def lam(n, kappa, tau):
    """(1 - Var(T), n kappa Cov(T, 1{T>0}), E T) for T with density prop. to exp{-n kappa rho_tau(-t)} phi(t)."""
    a = n * kappa
    f = lambda t: np.exp(-a * ((1 - tau) * t if t > 0 else -tau * t)) * norm.pdf(t)
    left = lambda g: quad(lambda t: g(t) * f(t), -np.inf, 0)[0]
    right = lambda g: quad(lambda t: g(t) * f(t), 0, np.inf)[0]
    Z = left(lambda t: 1.0) + right(lambda t: 1.0)
    m1 = (left(lambda t: t) + right(lambda t: t)) / Z
    m2 = (left(lambda t: t * t) + right(lambda t: t * t)) / Z
    return 1 - (m2 - m1 ** 2), a * (right(lambda t: t) / Z - m1 * right(lambda t: 1.0) / Z), m1


def t1_range(rng):
    print("=" * 100)
    print("T1. Range lemma")
    viol, lo_gap, hi_gap = 0, np.inf, np.inf
    for _ in range(4000):
        n = int(rng.integers(1, 9))
        tau = float(rng.choice([0.05, 0.1, 0.5, 0.9, 0.95, 0.99]))
        sigma = float(np.exp(rng.uniform(-2.5, 1)))
        s2 = float(np.exp(rng.uniform(-2, 1.5)))
        h = s2 / sigma
        lo, hi = -n * (1 - tau) * h, n * tau * h
        R = rng.normal(0, 1, (1, n)) * rng.choice([0.5, 3, 30]) + rng.choice([-50, -5, 0, 5, 50])
        po = posterior(R, tau, sigma, s2)
        viol += not (lo - 1e-9 < po["M"][0] < hi + 1e-9) or not (lo - 1e-9 <= po["mode"][0] <= hi + 1e-9)
        lo_gap, hi_gap = min(lo_gap, (po["M"][0] - lo) / h), min(hi_gap, (hi - po["M"][0]) / h)
    print(f"   violations in 4000 random cases: {viol}; closest approach to the bounds, in units of h: "
          f"{lo_gap:.1e} and {hi_gap:.1e}")


def t2_linear_end(rng):
    print("=" * 100)
    print("T2. Shrunken-mean end: slope of M on the mean of the residuals against lambda_n(kappa)")
    for tau in (0.95, 0.5, 0.05):
        for n in (1, 3, 5):
            R = rng.normal(-1.6 if tau > 0.5 else (1.6 if tau < 0.5 else 0.0), 1.4, (20000, n))
            for kappa in (0.05, 0.5, 1.0, 5.0):
                l1, l2, _ = lam(n, kappa, tau)
                row = []
                for s in (30.0, 300.0):
                    M = post_mean(R, tau, s / kappa, s * s)
                    A = np.column_stack([np.ones(R.shape[0]), R.mean(axis=1)])
                    coef, *_ = np.linalg.lstsq(A, M, rcond=None)
                    row.append((coef[1], float(np.abs(M - A @ coef).max())))
                print(f"   tau={tau} n={n} kappa={kappa:4.2f}: lambda = {l1:.3f} (= {l2:.3f}) | slope at s=30: "
                      f"{row[0][0]:.3f} (max nonlinear part {row[0][1]:.3f}) | s=300: {row[1][0]:.3f} ({row[1][1]:.4f})")


def t3_influence(rng):
    print("=" * 100)
    print("T3. Share of the total influence received by each order statistic (smallest ... largest).")
    print("    Gaussian location model, residuals r = v + e - z_tau; scales sigma = c * sigma0, s2 = 1.2")
    for tau, sigma0 in ((0.95, 0.074), (0.5, 0.37)):
        z = norm.ppf(tau)
        for n in (3, 5, 10):
            for c in (1.0, 4.0):
                B, eps = 4000, 1e-4
                R = np.sort(rng.normal(0, 1, (B, 1)) + rng.normal(0, 1, (B, n)) - z, axis=1)
                g = np.zeros((B, n))
                for j in range(n):
                    Rp, Rm = R.copy(), R.copy()
                    Rp[:, j] += eps
                    Rm[:, j] -= eps
                    g[:, j] = (post_mean(Rp, tau, c * sigma0, 1.2) - post_mean(Rm, tau, c * sigma0, 1.2)) / (2 * eps)
                share = g.mean(axis=0) / g.sum(axis=1).mean()
                print(f"   tau={tau} n={n:2d} c={c}: total {g.sum(axis=1).mean():.2f} | " + " ".join(f"{v:.2f}" for v in share))


def t4_best_in_family(rng, taus=(0.5, 0.9, 0.95), ms=(1, 2, 3, 5, 10), B=60000):
    print("=" * 100)
    print("T4. Gaussian mixed model y = v + e, v ~ N(0,1), e ~ N(0,1): m-shot excess pinball risk (x100) over")
    print("    knowing v. Bayes = shrunken mean + offset. OS* = best order statistic + offset. ALD* = posterior")
    print("    mean with location, sigma and s2 optimized + offset (tuned on one sample, evaluated on a fresh one).")

    def excess(pred, ynew, v, tau):
        return 100 * np.mean(check_loss(ynew - pred, tau) - check_loss(ynew - (v + norm.ppf(tau)), tau))

    def with_offset(stat, ynew, tau):
        return stat + np.quantile(ynew - stat, tau)

    def draw(m):
        v = rng.normal(0, 1, B)
        return v, v[:, None] + rng.normal(0, 1, (B, m)), v + rng.normal(0, 1, B)

    for tau in taus:
        for m in ms:
            v, Y, ynew = draw(m)
            w = m / (1.0 + m)

            def obj(th):
                return excess(with_offset(post_mean(Y - th[0], tau, np.exp(th[1]), np.exp(th[2])), ynew, tau), ynew, v, tau)

            best = None
            for st in ([norm.ppf(tau), np.log(0.5), np.log(1.0)], [0.0, np.log(1.0), np.log(1.0)],
                       [norm.ppf(tau), np.log(10.0), np.log(400.0)]):
                res = minimize(obj, st, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=220))
                if best is None or res.fun < best.fun:
                    best = res
            v2, Y2, yn2 = draw(m)
            ald = excess(with_offset(post_mean(Y2 - best.x[0], tau, np.exp(best.x[1]), np.exp(best.x[2])), yn2, tau), yn2, v2, tau)
            bayes = excess(with_offset(w * Y2.mean(axis=1), yn2, tau), yn2, v2, tau)
            Ys = np.sort(Y2, axis=1)
            os_best = min(excess(with_offset(Ys[:, j], yn2, tau), yn2, v2, tau) for j in range(m))
            pooled = excess(np.full(B, np.quantile(yn2, tau)), yn2, v2, tau)
            print(f"   tau={tau:<4} m={m:2d}: pooled {pooled:6.2f} | Bayes {bayes:5.2f} | ALD* {ald:5.2f} "
                  f"({100 * (ald / bayes - 1):+4.0f}%) | OS* {os_best:5.2f} ({100 * (os_best / bayes - 1):+4.0f}%) | "
                  f"ALD* sigma={np.exp(best.x[1]):.3g} s={np.exp(best.x[2] / 2):.3g}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="skip T4")
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t1_range(rng)
    t2_linear_end(rng)
    t3_influence(rng)
    if not a.fast:
        t4_best_in_family(rng)


if __name__ == "__main__":
    main()
