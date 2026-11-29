"""Checks of the exact posterior (teb.core) against quadrature and finite differences.

Run:  python -m pytest tests -q        (about a minute; none of these tests has been executed yet)
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from teb.core import Groups, check_loss, eb_objective, fit_eb, loo_residuals, posterior


def quad_summaries(r, tau, sigma, s2):
    """Posterior mean, mode and log marginal likelihood by adaptive quadrature."""
    s = np.sqrt(s2)
    S = lambda u: np.sum(check_loss(r - u, tau))
    V = lambda u: S(u) / sigma + u * u / (2 * s2)
    lo, hi = min(r.min(), 0) - 12 * s, max(r.max(), 0) + 12 * s
    um = minimize_scalar(V, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}).x
    V0 = V(um)
    f = lambda u: np.exp(-(V(u) - V0))
    kw = dict(points=sorted(set(np.r_[r, um].tolist())), limit=500, epsabs=0, epsrel=1e-11)
    Z = quad(f, lo, hi, **kw)[0]
    M = quad(lambda u: u * f(u), lo, hi, **kw)[0] / Z
    logL = len(r) * np.log(tau * (1 - tau) / sigma) + np.log(Z) - V0 - 0.5 * np.log(2 * np.pi * s2)
    return dict(M=M, mode=um, logL=logL)


def test_posterior_matches_quadrature():
    rng = np.random.default_rng(1)
    for _ in range(40):
        n = int(rng.integers(1, 7))
        tau = float(rng.choice([0.05, 0.5, 0.9, 0.95]))
        sigma = float(np.exp(rng.uniform(-2.5, 0.5)))
        s2 = float(np.exp(rng.uniform(-1.5, 1.0)))
        r = rng.normal(0, 1.2, n)
        a = posterior(r[None, :], tau, sigma, s2)
        q = quad_summaries(r, tau, sigma, s2)
        assert abs(a["M"][0] - q["M"]) < 1e-7 * max(1.0, abs(q["M"]))
        assert abs(a["logL"][0] - q["logL"]) < 1e-7 * max(1.0, abs(q["logL"]))
        assert abs(a["mode"][0] - q["mode"]) < 1e-5


def test_range_lemma():
    """-n(1-tau)h < M < n tau h for every data set, with h = s2 / sigma."""
    rng = np.random.default_rng(2)
    for _ in range(300):
        n = int(rng.integers(1, 8))
        tau = float(rng.choice([0.05, 0.5, 0.95]))
        sigma = float(np.exp(rng.uniform(-2, 1)))
        s2 = float(np.exp(rng.uniform(-2, 1)))
        h = s2 / sigma
        R = rng.normal(0, 1, (1, n)) * rng.choice([0.5, 5.0, 30.0]) + rng.choice([-40.0, 0.0, 40.0])
        po = posterior(R, tau, sigma, s2)
        assert -n * (1 - tau) * h - 1e-8 < po["M"][0] < n * tau * h + 1e-8
        assert -n * (1 - tau) * h - 1e-8 <= po["mode"][0] <= n * tau * h + 1e-8


def test_eb_gradient():
    rng = np.random.default_rng(3)
    N, G = 300, 80
    gid = rng.integers(0, G, N)
    X = np.column_stack([np.ones(N), rng.uniform(0, 2, N)])
    y = 1 + 2 * X[:, 1] + rng.normal(0, 1, G)[gid] + rng.normal(0, 1, N)
    groups = Groups(gid)
    th = np.array([1.2, 1.8, np.log(0.4), np.log(0.8)])
    _, g0 = eb_objective(th, y, X, groups, 0.9)
    gn = np.zeros_like(th)
    for j in range(th.size):
        e = np.zeros_like(th)
        e[j] = 1e-6
        gn[j] = (eb_objective(th + e, y, X, groups, 0.9)[0] - eb_objective(th - e, y, X, groups, 0.9)[0]) / 2e-6
    assert np.max(np.abs(g0 - gn)) < 1e-4 * max(1.0, np.max(np.abs(gn)))


def test_eb_self_consistency_and_loo():
    """At the EB optimum sigma = mean posterior check loss and s2 = mean posterior second moment (Thm 3.6(a));
    vectorized leave-one-out residuals agree with a direct computation."""
    rng = np.random.default_rng(4)
    N, G = 600, 150
    gid = rng.integers(0, G, N)
    X = np.column_stack([np.ones(N), rng.uniform(0, 2, N)])
    y = 1 + 2 * X[:, 1] + rng.normal(0, 1, G)[gid] + rng.normal(0, 1, N)
    groups = Groups(gid)
    fit = fit_eb(y, X, groups, 0.9)
    r = y - X @ fit["beta"]
    ES = Eu2 = 0.0
    for n, bk in groups.buckets.items():
        po = posterior(r[bk["idx"]], 0.9, fit["sigma"], fit["s2"])
        ES += po["ES"].sum()
        Eu2 += po["Eu2"].sum()
    assert abs(ES / N - fit["sigma"]) < 2e-3 * fit["sigma"]
    assert abs(Eu2 / groups.G - fit["s2"]) < 2e-3 * fit["s2"]
    e, m, rows = loo_residuals(r, groups, 0.9, fit["sigma"], fit["s2"], rows_out=True)
    i = rows[0]
    others = r[[j for j in np.where(gid == gid[i])[0] if j != i]]
    direct = r[i] - posterior(others[None, :], 0.9, fit["sigma"], fit["s2"])["M"][0]
    assert abs(direct - e[0]) < 1e-9
