"""Checks of teb.family_one: the center-shape duality, shapes outside (0, 1), the ends and the training."""
import numpy as np
from scipy.integrate import quad

from teb.core import check_loss
from teb.family import post_mean, post_mode, rule_posterior
from teb.family_one import (center_to_shape, rule_shape, shape_at, teb_start_one, train_one)


def quad_mean(r, p, sigma, s2):
    """Posterior mean under the working loss rho_p by direct quadrature (any real p)."""
    r = np.asarray(r, float)
    s = np.sqrt(s2)

    def logf(u):
        e = r - u
        return -np.sum(e * (p - (e < 0))) / sigma - u * u / (2 * s2)

    # the posterior is log-concave: locate its mode on a grid and integrate around it
    grid = np.linspace(min(r.min(), -1) - 60 * s, max(r.max(), 1) + 60 * s, 20001)
    vals = np.array([logf(u) for u in grid])
    u0, c = grid[vals.argmax()], vals.max()
    pts = sorted(set(r.tolist()) | {u0})
    lo, hi = u0 - 40 * s, u0 + 40 * s
    f = lambda u: np.exp(logf(u) - c)
    Z = quad(f, lo, hi, points=pts, limit=400)[0]
    return quad(lambda u: u * f(u), lo, hi, points=pts, limit=400)[0] / Z


def test_duality_center_is_shape():
    """b + M_tau(r - b; sigma, s2) = M_p(r; sigma, s2) with p = tau + b sigma / (m s2), also for the mode."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = int(rng.integers(1, 8))
        r = rng.normal(0, 1.5, (1, m))
        tau = float(rng.uniform(0.03, 0.97))
        sigma, s2 = float(np.exp(rng.normal(-0.5, 1))), float(np.exp(rng.normal(0, 1)))
        b = float(rng.normal(0, 2))
        p = tau + b * sigma / (m * s2)
        left = b + post_mean(r - b, tau, sigma, s2)[0]
        with np.errstate(invalid="ignore"):
            right = post_mean(r, p, sigma, s2)[0]
        assert abs(left - right) <= 1e-6 * (1 + abs(left))
        assert abs(b + post_mode(r - b, tau, sigma, s2)[0] - post_mode(r, p, sigma, s2)[0]) <= 1e-9 * (1 + abs(b))


def test_closed_form_for_shapes_outside_the_unit_interval():
    rng = np.random.default_rng(1)
    for p in (-0.4, 0.0, 1.0, 1.3):
        for _ in range(6):
            m = int(rng.integers(1, 4))
            r = rng.normal(0, 1, m)
            sigma, s2 = float(np.exp(rng.normal(-0.3, 0.5))), float(np.exp(rng.normal(0, 0.5)))
            with np.errstate(invalid="ignore", divide="ignore"):
                closed = post_mean(r[None, :], p, sigma, s2)[0]
            assert abs(closed - quad_mean(r, p, sigma, s2)) < 1e-6 * (1 + abs(closed))


def test_centered_monotone_lipschitz():
    rng = np.random.default_rng(2)
    for p in (-0.2, 0.3, 0.95, 1.1):
        for m in (1, 2, 5):
            assert abs(rule_shape(np.zeros((1, m)), p, 0.2, 1.0)[0]) < 1e-10
            for _ in range(60):
                r = rng.normal(0, 1, (1, m))
                d = np.abs(rng.normal(0, 0.5, (1, m)))
                a, b = rule_shape(r, p, 0.2, 1.0)[0], rule_shape(r + d, p, 0.2, 1.0)[0]
                assert b >= a - 1e-9 and b - a <= d.max() + 1e-9


def test_every_order_statistic_is_an_end():
    """sigma -> 0 with the shape in ((j-1)/m, j/m): the posterior mean tends to the j-th order statistic."""
    rng = np.random.default_rng(3)
    for m in (2, 3, 5, 8):
        r = np.sort(rng.normal(0, 1, (1, m)), axis=1)
        for j in range(1, m + 1):
            p = (j - 0.5) / m
            assert abs(post_mean(r, p, 1e-3, 1.0)[0] - r[0, j - 1]) < 5e-3
            assert abs(post_mode(r, p, 1e-3, 1.0)[0] - r[0, j - 1]) < 1e-12


def test_same_rule_as_the_center_coordinates():
    """rule_posterior of teb.family (center b) and rule_shape differ by a constant at each support size."""
    rng = np.random.default_rng(4)
    tau, scale = 0.9, 1.3
    for b, ls, lk in ((0.7, 0.2, 1.0), (-2.0, -0.5, 2.5), (4.0, 1.0, 0.0)):
        for m in (1, 3, 6):
            R = rng.normal(0, 1.5, (50, m))
            old = rule_posterior(R, tau, (b, ls, lk), scale)
            new = rule_shape(R, center_to_shape(b, ls, lk, tau, m), ls, lk, scale)
            assert np.ptp(old - new) < 1e-7
    assert shape_at("c", (0.5,), 0.9, 5) == 0.9 + 0.1
    assert shape_at("pc", (0.4, 0.5), 0.9, 5) == 0.4 + 0.1
    assert teb_start_one(1.0, 0.5, 1.0, 0.9, "p")[0] == 0.9 and teb_start_one(1.0, 0.5, 1.0, 0.9, "c")[0] == 0.0
    assert teb_start_one(1.0, 0.5, 1.0, 0.9)[:2] == (0.9, 0.0)                     # default path: (p, c, log s, log kappa)


def episodes(design, E, m, rng):
    v = rng.standard_normal(E)
    if design == "gauss":
        e = rng.standard_normal((E, m + 1))
    else:                                                    # heavy tails
        e = rng.standard_t(3, (E, m + 1)) / np.sqrt(3.0)
    R = v[:, None] + e
    return R[:, :m], R[:, m]


def best_offset_risk(e, tau):
    return float(np.mean(check_loss(e - np.quantile(e, tau), tau)))


def test_training_reaches_the_bayes_rule_of_the_gaussian_mixed_model():
    rng = np.random.default_rng(5)
    tau = 0.9
    ep = {m: episodes("gauss", 4000, m, rng) for m in (1, 3)}
    te = {m: episodes("gauss", 40000, m, rng) for m in (1, 3)}
    for path in ("pc", "p", "c"):
        rule = train_one(ep, tau, 1.0, path=path, rng=np.random.default_rng(0), maxiter=120)
        for m, (S, q) in te.items():
            bayes = best_offset_risk(q - (m / (1.0 + m)) * S.mean(axis=1), tau)
            assert best_offset_risk(q - rule.summary(S), tau) <= 1.02 * bayes
        assert set(rule.offsets) == {1, 3} and abs(sum(rule.weights.values()) - 1.0) < 1e-12
        assert np.allclose(rule.predict(te[1][0]) - rule.summary(te[1][0]), rule.offset(1))
        assert rule.offset(2) in (rule.offset(1), rule.offset(3))            # nearest trained size


def test_the_search_moves_the_shape_under_heavy_tails():
    """With t3 errors, tau = 0.95 and five support rows the best member is a smoothed central order statistic:
    a free shape must not do worse than the shape tied to the level, and it should move toward the middle."""
    rng = np.random.default_rng(6)
    tau, m = 0.95, 5
    ep = {m: episodes("t3", 6000, m, rng)}
    S, q = episodes("t3", 60000, m, rng)
    free = train_one(ep, tau, 1.0, path="p", rng=np.random.default_rng(0))
    assert free.kind == "posterior" and free.shape(m) < 0.85
    tied = min(best_offset_risk(q - rule_shape(S, tau, ls, lk), tau) for ls in (-1.5, 0.0, 1.5, 3.0) for lk in (-2.0, 0.0, 1.5, 3.0, 4.0))
    assert best_offset_risk(q - free.summary(S), tau) <= tied * 1.002
