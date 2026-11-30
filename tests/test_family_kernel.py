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


# ---- the statements of Sections 4 and 5 of v0.6 with weights: sums of weights in the place of counts

def test_duality_with_total_weight():
    """Theorem 4.1 with weights: b + M_p(r - b; w) = M_{p'}(r; w), p' = p + b sigma / (W s^2), W the total weight."""
    rng = np.random.default_rng(11)
    for _ in range(100):
        m = int(rng.integers(1, 8))
        R, W = rng.normal(size=(1, m)) * 2, rng.uniform(0.05, 1.5, size=(1, m))
        p, b = rng.uniform(-0.3, 1.3), rng.normal() * 1.5
        sigma, s2 = np.exp(rng.normal() * 0.7), np.exp(rng.normal() * 0.7)
        lhs = b + post_mean_w(R - b, W, p, sigma, s2)[0]
        rhs = post_mean_w(R, W, p + b * sigma / (W.sum() * s2), sigma, s2)[0]
        assert abs(lhs - rhs) < 1e-9


def test_order_statistic_end_is_the_weighted_quantile():
    """Theorem 4.2(a) with weights: as sigma -> 0 the mean tends to the weighted p-quantile of the support."""
    rng = np.random.default_rng(12)
    done = 0
    while done < 60:
        m = int(rng.integers(2, 8))
        r, w, p = np.sort(rng.normal(size=m) * 2), rng.uniform(0.1, 1.0, size=m), rng.uniform(0.05, 0.95)
        cw = np.cumsum(w)
        if np.min(np.abs(cw - p * cw[-1])) < 0.05 * cw[-1]:      # p W on a jump: the limit is not unique
            continue
        k = int(np.searchsorted(cw, p * cw[-1]))
        assert abs(post_mean_w(r[None], w[None], p, 1e-4, 1.0)[0] - r[k]) < 2e-2
        done += 1


def test_linear_end_is_a_shrunken_weighted_mean():
    """Theorem 4.2(b) with weights: g -> lam * (weighted mean), lam = 1 - Var(T), T with density proportional to
    exp{-W kappa rho_p(-t)} phi(t): the shrinkage depends on the weights through their total only."""
    def lam(Wk, p):
        def d(t):
            x = -t
            return np.exp(-Wk * x * (p - (x < 0)) - t * t / 2)
        z = quad(d, -40, 40, points=[0.0], limit=400)[0]
        m1 = quad(lambda t: t * d(t), -40, 40, points=[0.0], limit=400)[0] / z
        m2 = quad(lambda t: t * t * d(t), -40, 40, points=[0.0], limit=400)[0] / z
        return 1.0 - (m2 - m1 * m1)

    rng = np.random.default_rng(13)
    for _ in range(15):
        m = int(rng.integers(1, 7))
        r, w = rng.normal(size=m), rng.uniform(0.05, 1.0, size=m)
        p, kappa, s = rng.uniform(0.1, 0.9), np.exp(rng.normal() * 0.8), 5000.0
        g = post_mean_w(r[None], w[None], p, s / kappa, s * s)[0] - post_mean_w(np.zeros((1, m)), w[None], p, s / kappa, s * s)[0]
        assert abs(g - lam(w.sum() * kappa, p) * np.sum(w * r) / w.sum()) < 5e-3


def test_rule_is_monotone_and_one_lipschitz():
    """Theorem 4.2(c) with weights: positive partial derivatives in the residuals whose sum is below one, so the rule
    is 1-Lipschitz in the sup norm (what the coverage of learned backbones and the oracle inequality use)."""
    rng = np.random.default_rng(14)
    eps = 1e-5
    for _ in range(60):
        m = int(rng.integers(1, 6))
        r, w = rng.normal(size=m) * 1.5, rng.uniform(0.05, 1.2, size=m)
        p, sigma, s2 = rng.uniform(0.05, 0.95), np.exp(rng.normal() * 0.5), np.exp(rng.normal() * 0.5)
        grad = np.array([(post_mean_w((r + eps * np.eye(m)[j])[None], w[None], p, sigma, s2)[0]
                          - post_mean_w((r - eps * np.eye(m)[j])[None], w[None], p, sigma, s2)[0]) / (2 * eps)
                         for j in range(m)])
        assert grad.min() > -1e-7 and grad.sum() < 1.0


def test_derivative_in_a_weight_is_bounded():
    """|dM / dw_j| <= max(p, 1 - p) s^2 / sigma whatever the total weight: the bound the oracle inequality needs for
    the two parameters of the kernel."""
    rng = np.random.default_rng(15)
    for _ in range(150):
        m = int(rng.integers(1, 6))
        r = rng.normal(size=m) * 1.5
        w = rng.uniform(1e-3, 1.0, size=m) * rng.choice([1e-3, 0.1, 1.0])
        p, sigma, s2 = rng.uniform(0.05, 0.95), np.exp(rng.normal() * 0.5), np.exp(rng.normal() * 0.5)
        j = int(rng.integers(0, m))
        eps = 1e-6 * max(w[j], 1e-3)
        wp, wm = w.copy(), w.copy()
        wp[j] += eps
        wm[j] -= eps
        d = (post_mean_w(r[None], wp[None], p, sigma, s2)[0] - post_mean_w(r[None], wm[None], p, sigma, s2)[0]) / (2 * eps)
        assert abs(d) <= max(p, 1 - p) * s2 / sigma * (1 + 1e-4)


def test_mode_is_a_median_and_variance_is_bounded():
    """Proposition H.1 of v0.6: with weights the posterior mode is still the median of the m residuals and the m + 1
    centers mu_k = h (p Pi - Pi_k), Pi_k the weight of the k smallest residuals; and the posterior variance is at
    most s^2."""
    from scipy.optimize import minimize_scalar

    rng = np.random.default_rng(16)
    for _ in range(120):
        m = int(rng.integers(1, 7))
        r, w = rng.normal(size=m) * 1.5, rng.uniform(0.05, 1.2, size=m)
        p, sigma, s2 = rng.uniform(-0.2, 1.2), np.exp(rng.normal() * 0.6), np.exp(rng.normal() * 0.6)
        h = s2 / sigma
        order = np.argsort(r)
        cw = np.concatenate([[0.0], np.cumsum(w[order])])
        centers = h * (p * cw[-1] - cw)
        median = np.sort(np.concatenate([r, centers]))[m]

        def V(u):
            e = r - u
            return np.sum(w * e * (p - (e < 0))) / sigma + u * u / (2 * s2)

        lo, hi = min(r.min(), centers.min()) - 1.0, max(r.max(), centers.max()) + 1.0
        res = minimize_scalar(V, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10))
        assert V(median) <= res.fun + 1e-9                    # the median attains the minimum of the potential
        assert abs(res.x - median) < 1e-4                     # and the minimizer is unique

        def moment(k):
            top = -V(median)
            f = lambda u: u ** k * np.exp(-V(u) - top)
            pts = np.sort(np.concatenate([r, [median]]))
            return quad(f, lo - 12 * np.sqrt(s2), hi + 12 * np.sqrt(s2), points=pts, limit=400)[0]

        z, m1, m2 = moment(0), moment(1), moment(2)
        assert m2 / z - (m1 / z) ** 2 <= s2 * (1 + 1e-6)
