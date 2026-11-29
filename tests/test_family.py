"""Checks of the rule family (teb.family): centering, the two ends of the family and the training."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from teb.core import check_loss
from teb.family import (class_of, loo_loss, post_mean, post_mode, rule_linear, rule_posterior, teb_start,
                        train_class, train_family)


def test_size_classes():
    assert [class_of(m) for m in (1, 2, 3, 4, 5, 6, 10, 11, 500)] == [0, 1, 2, 3, 3, 4, 4, 5, 5]


def test_centered_rule_is_b_at_b():
    """A support whose residuals all equal b is mapped to b: the rule shrinks toward b."""
    for tau in (0.1, 0.5, 0.95):
        for theta in ((0.0, 0.0, 1.0), (0.7, 1.5, -1.0), (-1.2, -0.5, 3.0)):
            for m in (1, 3, 7):
                scale = 0.8
                R = np.full((2, m), theta[0] * scale)
                assert np.allclose(rule_posterior(R, tau, theta, scale), theta[0] * scale, atol=1e-9)


def test_monotone_and_lipschitz():
    rng = np.random.default_rng(0)
    theta, scale, tau = (0.2, 0.3, 1.5), 1.0, 0.9
    for _ in range(200):
        m = int(rng.integers(1, 6))
        r = rng.normal(0, 1, (1, m))
        d = np.abs(rng.normal(0, 0.5, (1, m)))
        a, b = rule_posterior(r, tau, theta, scale)[0], rule_posterior(r + d, tau, theta, scale)[0]
        assert b >= a - 1e-10
        assert b - a <= d.max() + 1e-10


def lam(n, kappa, tau):
    """Shrinkage weight of the linear end: 1 - Var(T), T ~ exp{-n kappa rho_tau(-t)} phi(t)."""
    a = n * kappa
    f = lambda t: np.exp(-a * ((1 - tau) * t if t > 0 else -tau * t)) * norm.pdf(t)
    parts = lambda g: quad(lambda t: g(t) * f(t), -np.inf, 0)[0] + quad(lambda t: g(t) * f(t), 0, np.inf)[0]
    Z = parts(lambda t: 1.0)
    m1, m2 = parts(lambda t: t) / Z, parts(lambda t: t * t) / Z
    return 1 - (m2 - m1 ** 2)


def test_linear_end_of_the_family():
    """Two-ends theorem: with s large and kappa = s / sigma fixed, M is linear in the mean with weight lambda."""
    rng = np.random.default_rng(1)
    s = 300.0
    for tau, n, kappa in ((0.95, 1, 1.0), (0.95, 3, 0.5), (0.5, 3, 2.0), (0.05, 5, 0.2)):
        R = rng.normal(-1.0, 1.3, (4000, n))
        M = post_mean(R, tau, s / kappa, s * s)
        A = np.column_stack([np.ones(R.shape[0]), R.mean(axis=1)])
        coef, *_ = np.linalg.lstsq(A, M, rcond=None)
        resid = M - A @ coef
        assert abs(coef[1] - lam(n, kappa, tau)) < 0.01
        assert np.abs(resid).max() < 0.05


def test_order_statistic_end_of_the_family():
    """sigma -> 0: the posterior mean approaches the order statistic of rank ceil(tau n)."""
    rng = np.random.default_rng(2)
    for tau, n in ((0.95, 3), (0.5, 5), (0.3, 4)):
        R = rng.normal(0, 1, (200, n))
        k = int(np.ceil(tau * n))
        target = np.sort(R, axis=1)[:, k - 1]
        assert np.abs(post_mean(R, tau, 1e-3, 1.0) - target).max() < 0.05
        assert np.abs(post_mode(R, tau, 1e-3, 1.0) - target).max() < 0.05


def test_rule_linear():
    R = np.array([[1.0, 3.0], [0.0, 0.0]])
    g = np.exp(0.3)
    assert np.allclose(rule_linear(R, 0.3), (2 * g / (1 + 2 * g)) * np.array([2.0, 0.0]))


def gaussian_episodes(rng, m, E, sv=1.0):
    v = rng.normal(0, sv, E)
    return v[:, None] + rng.normal(0, 1, (E, m)), v + rng.normal(0, 1, E)


def test_training_recovers_the_mixed_model_rule():
    """In the Gaussian mixed model the Bayes rule is the shrunken mean plus an offset. The trained rule must be
    as good, on fresh episodes, up to noise."""
    rng = np.random.default_rng(3)
    for tau, m in ((0.9, 1), (0.9, 3), (0.5, 2)):
        S, q = gaussian_episodes(rng, m, 3000)
        cr = train_class([(S, q)], tau, scale=float(np.std(q)))
        assert cr is not None and cr.kind in ("linear", "posterior")
        S2, q2 = gaussian_episodes(rng, m, 20000)
        pred = rule_linear(S2, cr.theta[0]) if cr.kind == "linear" else rule_posterior(S2, tau, cr.theta, float(np.std(q)))
        ours = np.mean(check_loss(q2 - pred - cr.delta, tau))
        bayes = loo_loss(q2 - (m / (1.0 + m)) * S2.mean(axis=1), tau)[0]
        assert ours < 1.04 * bayes


def test_train_family_and_predict():
    rng = np.random.default_rng(4)
    ep = {m: gaussian_episodes(rng, m, 800) for m in (1, 2, 5)}
    fam = train_family(ep, 0.9, scale=1.4, starts=[teb_start(1.4, 0.3, 1.0, 2.0)], rng=rng)
    assert set(fam.rules) == {0, 1, 3}
    out = fam.predict(rng.normal(0, 1, (7, 2)))
    assert out.shape == (7,) and np.all(np.isfinite(out))
    assert fam.class_for(4) == 3 and fam.class_for(30) == 3          # nearest trained class when one is missing
    assert np.isfinite(fam.loss(1))
