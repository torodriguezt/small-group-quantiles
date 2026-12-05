"""teb/family_mode.py (6 Dec 2026): the closed form of the mode against a brute-force minimization, its limits, the
clipped identity with one observation, and the training by the criterion (3).
Run with pytest, or `python tests/test_family_mode.py`."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from teb.family_mode import rule_mode, train_mode  # noqa: E402
from teb.family import post_mode  # noqa: E402


def brute_mode(r, p, c, lo=-30.0, hi=30.0, n=600001):
    """argmin over a fine grid of sum_i rho_p(r_i - u) + u^2 / (2 c), the objective of the mode up to kappa / s."""
    u = np.linspace(lo, hi, n)
    x = r[None, :] - u[:, None]
    obj = (x * (p - (x < 0))).sum(axis=1) + u * u / (2.0 * c)
    return u[int(np.argmin(obj))]


def test_closed_form_is_the_mode():
    rng = np.random.default_rng(0)
    for p in (0.1, 0.5, 0.93, -0.4, 1.6):                # shapes outside (0, 1) are members as well
        for m in (1, 2, 5):
            for c in (0.3, 2.0, 7.0):
                r = 2.0 * rng.normal(size=m)
                exact = post_mode(r[None, :], p, 1.0, c)[0]
                assert abs(exact - brute_mode(r, p, c)) < 2e-4, (p, m, c, r)


def test_one_observation_is_a_clipped_identity():
    r = np.linspace(-6, 6, 241)[:, None]
    for p, lc in ((0.9, 0.7), (0.2, -0.5), (1.3, 0.0)):
        c = np.exp(lc)
        lo, hi = c * (p - 1.0), c * p
        want = np.clip(r[:, 0], lo, hi) - np.clip(0.0, lo, hi)
        assert np.allclose(rule_mode(r, p, lc), want)


def test_ends():
    rng = np.random.default_rng(1)
    R = rng.normal(size=(50, 5))
    p = 0.7                                               # p m = 3.5: the order statistic r_(4)
    big = rule_mode(R, p, 12.0)
    assert np.allclose(big, np.sort(R, axis=1)[:, 3])
    assert np.allclose(rule_mode(R, p, -12.0), 0.0, atol=1e-4)


def episodes(seed=3, n=1500, tau=0.9):
    """Location-scale groups: the best rule is far from an order statistic for one observation."""
    rng = np.random.default_rng(seed)
    ep = {}
    for m in (1, 2, 3):
        u, s = rng.normal(size=n), np.exp(0.6 * rng.normal(size=n))
        ep[m] = (u[:, None] + s[:, None] * rng.normal(size=(n, m)), u + s * rng.normal(size=n))
    return ep


def test_training():
    tau = 0.9
    ep = episodes(tau=tau)
    free = train_mode(ep, tau, 1.0, path="p", rng=np.random.default_rng(0))
    fixed = train_mode(ep, tau, 1.0, path="tau", rng=np.random.default_rng(0))
    assert fixed.theta[0] == tau
    assert free.criterion <= fixed.criterion * (1 + 1e-3)          # the free shape searches a superset
    # not worse than the two ends at the level, which are points of the grid: near pooled (c small) and the order
    # statistic r_(ceil(tau m)) (c large)
    from teb.family import loo_loss
    for lc in (-7.0, 7.5):
        val = np.mean([loo_loss(q - rule_mode(S, tau, lc), tau)[0] for S, q in ep.values()])
        assert free.criterion <= val + 1e-12 and fixed.criterion <= val + 1e-12
    pred = free.predict(ep[2][0][:7])
    assert pred.shape == (7,) and np.all(np.isfinite(pred))
    d = free.describe()
    assert d["kind"] == "mode" and set(d["offsets"]) == {1, 2, 3}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok")
