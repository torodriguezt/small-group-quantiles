"""Checks of the kernel-weighted family (teb.family_kernel)."""
import numpy as np
from scipy.integrate import quad

from teb.core import posterior
from teb.family_kernel import kernel_weights, post_mean_w, rule_kernel, train_kernel
from teb.family_one import rule_shape, train_one


def quad_mean(r, w, p, sigma, s2):
    """Posterior mean by quadrature: pi(u) prop. to exp(-sum w_j rho_p((r_j - u) / sigma)) N(u; 0, s2)."""
    def logd(u):
        e = (r - u) / sigma
        return -np.sum(w * e * (p - (e < 0))) - u * u / (2 * s2)
    grid = np.linspace(r.min() - 12 * np.sqrt(s2) - 5, r.max() + 12 * np.sqrt(s2) + 5, 20001)
    top = max(logd(u) for u in grid)
    pts = np.sort(r)
    num = quad(lambda u: u * np.exp(logd(u) - top), grid[0], grid[-1], points=pts, limit=400)[0]
    den = quad(lambda u: np.exp(logd(u) - top), grid[0], grid[-1], points=pts, limit=400)[0]
    return num / den


def test_unit_weights_match_core():
    rng = np.random.default_rng(0)
    for m in (1, 2, 5, 12):
        R = rng.normal(size=(50, m)) * 1.5
        for tau, sigma, s2 in ((0.5, 0.4, 1.0), (0.9, 0.2, 0.5), (0.05, 1.0, 2.0)):
            a = post_mean_w(R, np.ones_like(R), tau, sigma, s2)
            b = posterior(R, tau, sigma, s2)["M"]
            assert np.allclose(a, b, atol=1e-10), (m, tau)


def test_weighted_matches_quadrature():
    rng = np.random.default_rng(1)
    for m in (1, 3, 6):
        for p in (0.5, 0.9, 0.08, 1.3, -0.2):                  # shapes outside [0, 1] are members too
            R = rng.normal(size=(6, m))
            W = rng.uniform(0.05, 1.0, size=(6, m))
            sigma, s2 = 0.5, 0.8
            got = post_mean_w(R, W, p, sigma, s2)
            want = np.array([quad_mean(R[i], W[i], p, sigma, s2) for i in range(R.shape[0])])
            assert np.allclose(got, want, atol=2e-6), (m, p, np.abs(got - want).max())


def test_zero_weight_rows_are_ignored():
    rng = np.random.default_rng(2)
    R = rng.normal(size=(20, 5))
    W = np.ones_like(R)
    W[:, 3:] = 0.0
    a = post_mean_w(R, W, 0.7, 0.3, 1.2)
    b = posterior(R[:, :3], 0.7, 0.3, 1.2)["M"]
    assert np.allclose(a, b, atol=1e-10)


def test_rule_reduces_to_the_unweighted_family():
    rng = np.random.default_rng(3)
    R = rng.normal(size=(40, 4))
    D = rng.uniform(0, 3, size=R.shape)
    p, c, ls, lk = 0.8, 0.4, 0.3, 1.1
    want = rule_shape(R, p + c / 4, ls, lk, 1.0)
    assert np.allclose(rule_kernel(R, D, (p, c, ls, lk, 0.0, 1.0)), want, atol=1e-10)      # floor 1: no kernel
    assert np.allclose(rule_kernel(R, D, (p, c, ls, lk, 25.0, 0.0)), want, atol=1e-6)      # infinite range
    assert np.allclose(kernel_weights(D, 0.0, 0.25), 0.25 + 0.75 * np.exp(-D))


def test_training_uses_the_kernel_when_the_effect_drifts():
    """Group effect = OU process in z: the trained rule must find a finite range and beat the unweighted member."""
    rng = np.random.default_rng(4)
    tau, G, n = 0.8, 1500, 6
    z = rng.uniform(0, 4, size=(G, n))
    order = np.argsort(z, axis=1)
    zs = np.take_along_axis(z, order, axis=1)
    b = np.empty((G, n))
    b[:, 0] = rng.normal(size=G)
    for j in range(1, n):
        rho = np.exp(-(zs[:, j] - zs[:, j - 1]) / 0.7)
        b[:, j] = rho * b[:, j - 1] + np.sqrt(1 - rho ** 2) * rng.normal(size=G)
    y = b + 0.3 * rng.normal(size=(G, n))
    ep, epk = {}, {}
    for m in (1, 3, 5):
        S, q, D = y[:, :m], y[:, m], np.abs(zs[:, :m] - zs[:, [m]])
        ep[m], epk[m] = (S, q), (S, q, D)
    one = train_one(ep, tau, float(y.std()), rng=rng)
    assert one.kind == "posterior"
    ker = train_kernel(epk, tau, float(y.std()), one.theta, rng=rng)
    assert ker.criterion <= ker.criterion_start + 1e-12
    assert ker.criterion < 0.97 * one.criterion
    assert np.exp(ker.theta[4]) < 20.0
