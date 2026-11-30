"""The pieces added on 1 Dec 2026: the lqmm-type predictor and the two simulation designs."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

from teb.rules_extra import ald_moments, blp_ald  # noqa: E402


def _ald(rng, tau, sigma, size):
    pos = rng.random(size) < (1 - tau)
    return np.where(pos, rng.exponential(sigma / tau, size), -rng.exponential(sigma / (1 - tau), size))


def test_ald_moments():
    rng = np.random.default_rng(0)
    for tau, sigma in ((0.05, 0.7), (0.5, 1.3), (0.95, 0.4)):
        e = _ald(rng, tau, sigma, 2_000_000)
        mu, v = ald_moments(tau, sigma)
        assert abs(e.mean() - mu) < 0.02 * np.sqrt(v)
        assert abs(e.var() / v - 1) < 0.02


def test_blp_is_the_linear_regression_of_the_effect():
    rng = np.random.default_rng(1)
    tau, sigma, s2, m, n = 0.95, 0.4, 0.8, 3, 400_000
    u = rng.normal(0, np.sqrt(s2), n)
    R = u[:, None] + _ald(rng, tau, sigma, (n, m))
    slope, intercept = np.polyfit(R.mean(axis=1), u, 1)
    pred = blp_ald(R, tau, sigma, s2)
    assert np.allclose(pred, intercept + slope * R.mean(axis=1), atol=0.01)


def test_new_designs_have_the_stated_quantile_and_keep_the_old_seeds():
    import designs as D
    for d in ("skew_effects", "small_var"):
        s = D.simulate(d, 0.95, G=3000, seed=3)
        assert abs(np.mean(s["y"] <= s["q"]) - 0.95) < 0.005
    assert D.DESIGNS[:8] == ("normal", "skewed_het", "group_scale", "t3", "informative", "informative_strong",
                             "locscale", "het_strong")
    a, b = D.simulate("normal", 0.9, G=500, seed=5), D.simulate("small_var", 0.9, G=500, seed=5)
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["gid"], b["gid"])
