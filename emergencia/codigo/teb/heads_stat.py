"""Statistical rivals of the trained family (3 Dec 2026), for the second simulated review (R1, questions 1 and 2):
predict with a model fitted to the data by likelihood instead of a rule trained on the task. Each one works on the
residuals of a backbone and returns, for a support of m residuals of a group, a tau-quantile of a new residual of
the same group:

  ALDPRED  the predictive quantile of the working model of the paper: asymmetric Laplace errors of scale sigma at
           level tau and a N(0, s2) group effect, at the scales of its marginal likelihood. It is the tau-quantile
           of r0 = u + e0 with u drawn from its exact posterior, where the posterior mode or mean plugs in one value.
           Computed exactly: the posterior is a mixture of truncated normals and the noise CDF is exponential.
  LSEB     the conjugate Gaussian location-scale model, sigma_g^2 ~ IG(a0, b0), u_g | sigma_g^2 ~ N(v0, sigma_g^2 /
           kappa0), r_gi ~ N(u_g, sigma_g^2), with a Student-t predictive. Its four constants are chosen by the
           marginal likelihood of the groups. The t rule of teb.rules_extra is the same formula with the constants
           trained by the pinball loss of the task: the two differ only in how the constants are chosen.
  NPMLE    the Kiefer-Wolfowitz nonparametric maximum likelihood estimate of the joint law of the location and the
           scale of the groups on a fixed grid (Koenker and Mizera solve it as a convex program; Gu and Koenker use
           the location-scale version for longitudinal data; references to be checked before citing), normal within
           groups, fitted here by EM. Predictive: a mixture of normals with the posterior weights of the grid points.

None of them is trained on the task; in the harnesses every method still receives the conformal offset per support
size. Fitting uses all the groups of the fit rows, single-row groups included, as a fit of the model to the data.

Status: written on 3 Dec 2026; tests/test_heads_stat.py checks them on synthetic data. Not yet run on real data.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, ndtr

from .core import Groups, fit_eb, log_phi_diff, posterior


def _rows(R):
    return np.atleast_2d(np.asarray(R, float))


def _bisect(cdf, lo, hi, level, iters=55):
    """Vectorized bisection for cdf(q) = level, cdf nondecreasing with cdf(lo) < level <= cdf(hi)."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = cdf(mid) < level
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def group_stats(res, gid, rows):
    """Size, mean and within sum of squares of every group among `rows` (any order)."""
    rows = np.asarray(rows)
    r = np.asarray(res, float)[rows]
    _, inv, n = np.unique(np.asarray(gid)[rows], return_inverse=True, return_counts=True)
    mean = np.bincount(inv, weights=r) / n
    ss = np.bincount(inv, weights=(r - mean[inv]) ** 2)
    return n.astype(float), mean, ss


# ------------------------------------------------------------------------------------------------ ALD predictive
def ald_cdf(x, tau, sigma):
    """CDF of the asymmetric Laplace law with density tau (1 - tau) / sigma exp(-rho_tau(x) / sigma)."""
    x = np.asarray(x, float)
    return np.where(x < 0, tau * np.exp((1.0 - tau) * np.minimum(x, 0.0) / sigma),
                    1.0 - (1.0 - tau) * np.exp(-tau * np.maximum(x, 0.0) / sigma))


def _single_piece(E, s2):
    """The posterior of u without data: one untruncated piece N(0, s2)."""
    return dict(w=np.ones((E, 1)), mu=np.zeros(1), lo=np.full((E, 1), -np.inf), hi=np.full((E, 1), np.inf),
                ld=np.zeros((E, 1)), ok=np.ones((E, 1), bool), s=float(np.sqrt(s2)))


def ald_predictive_cdf(q, P, tau, sigma):
    """P(r0 <= q | support), one q per row, exactly. P holds the pieces of the posterior (teb.core._pieces): u is
    N(mu_k, s2) truncated to (lo_k, hi_k) with probability w_k. On each piece E[F_ALD(q - u)] is a sum of three
    Gaussian integrals of exponentials, written in logs."""
    w, lo, hi, ld, ok, s = P["w"], P["lo"], P["hi"], P["ld"], P["ok"], P["s"]
    mu = np.broadcast_to(P["mu"], lo.shape)
    q = np.asarray(q, float)[:, None]
    below, above = ok & (q > lo), ok & (q < hi)        # the piece has mass left of q, right of q
    a, b = (lo - mu) / s, (hi - mu) / s
    zt, zb = (np.minimum(hi, q) - mu) / s, (np.maximum(lo, q) - mu) / s
    h1, h2 = tau * s / sigma, (1.0 - tau) * s / sigma
    ldz = np.where(ok, ld, 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        la1 = log_phi_diff(np.where(below, a, 0.0), np.where(below, zt, 1.0))
        la2 = (np.log1p(-tau) + tau * (mu - q) / sigma + 0.5 * h1 ** 2
               + log_phi_diff(np.where(below, a - h1, 0.0), np.where(below, zt - h1, 1.0)))
        lb = (np.log(tau) + (1.0 - tau) * (q - mu) / sigma + 0.5 * h2 ** 2
              + log_phi_diff(np.where(above, zb + h2, 0.0), np.where(above, b + h2, 1.0)))
        ek = (np.where(below, np.exp(la1 - ldz) - np.exp(la2 - ldz), 0.0)
              + np.where(above, np.exp(lb - ldz), 0.0))
    return np.sum(w * ek, axis=1)


def ald_predictive_quantile(R, tau, sigma, s2, level=None, chunk=4000, iters=50):
    """Quantile of level `level` (default tau) of r0 = u + e0 given the support R, under e ~ ALD(0, sigma, tau) and
    u ~ N(0, s2): bisection on the exact predictive CDF, inside the posterior mean +- 12 posterior standard
    deviations +- 40 sigma / min(tau, 1 - tau), where the CDF is below exp(-17) and above 1 - exp(-17)."""
    R = _rows(R)
    level = float(tau if level is None else level)
    E = R.shape[0]
    out = np.empty(E)
    pad = 40.0 * sigma / min(tau, 1.0 - tau)
    for s0 in range(0, E, chunk):
        Rc = R[s0:s0 + chunk]
        if Rc.shape[1] == 0:
            P, M, half = _single_piece(Rc.shape[0], s2), np.zeros(Rc.shape[0]), 12.0 * np.sqrt(s2) + pad
        else:
            po = posterior(Rc, tau, sigma, s2)
            P, M = po["pieces"], po["M"]
            half = 12.0 * np.sqrt(np.maximum(po["var"], 0.0)) + pad
        out[s0:s0 + chunk] = _bisect(lambda q, P=P: ald_predictive_cdf(q, P, tau, sigma), M - half, M + half, level,
                                     iters)
    return out


class ALDPredictive:
    """The predictive tau-quantile of the working model at fixed scales, around an intercept."""

    name = "ALDPRED"

    def __init__(self, tau, sigma, s2, intercept=0.0, converged=None):
        self.tau, self.sigma, self.s2, self.intercept = float(tau), float(sigma), float(s2), float(intercept)
        self.converged = converged

    def predict(self, R, level=None):
        R = _rows(R)
        return self.intercept + ald_predictive_quantile(R - self.intercept, self.tau, self.sigma, self.s2, level)

    def describe(self):
        return dict(sigma=self.sigma, s2=self.s2, intercept=self.intercept, converged=self.converged)


def fit_ald(res, gid, fit_rows, tau, maxiter=400) -> ALDPredictive:
    """Intercept, sigma and s2 of the working model on the residuals of a backbone, by exact marginal likelihood
    (teb.core.fit_eb with an intercept only, as the tempered-EB head of teb.heads_extra)."""
    res = np.asarray(res, float)
    eb = fit_eb(res, np.ones((res.size, 1)), Groups(gid, fit_rows), tau, maxiter=maxiter)
    return ALDPredictive(tau, eb["sigma"], eb["s2"], float(eb["beta"][0]), bool(eb["converged"]))


# ------------------------------------------------------------------------------- conjugate location-scale model
def nig_log_marginal(n, mean, ss, v0, kappa0, a0, b0):
    """Log marginal likelihood of groups with n residuals of mean `mean` and within sum of squares `ss` under
    sigma^2 ~ IG(a0, b0), u | sigma^2 ~ N(v0, sigma^2 / kappa0), r_i ~ N(u, sigma^2)."""
    kn = kappa0 + n
    an = a0 + 0.5 * n
    bn = b0 + 0.5 * ss + 0.5 * kappa0 * n * (mean - v0) ** 2 / kn
    return (0.5 * np.log(kappa0 / kn) + a0 * np.log(b0) - an * np.log(bn) + gammaln(an) - gammaln(a0)
            - 0.5 * n * np.log(2.0 * np.pi))


class LocationScaleEB:
    """Student-t predictive of the conjugate location-scale model with constants (v0, kappa0, a0, b0)."""

    name = "LSEB"

    def __init__(self, tau, v0, kappa0, a0, b0, loglik=None, converged=None):
        self.tau = float(tau)
        self.v0, self.kappa0, self.a0, self.b0 = float(v0), float(kappa0), float(a0), float(b0)
        self.loglik, self.converged = loglik, converged

    def predict(self, R, level=None):
        R = _rows(R)
        level = self.tau if level is None else float(level)
        m = R.shape[1]
        rb = R.mean(axis=1)
        ss = ((R - rb[:, None]) ** 2).sum(axis=1)
        kn = self.kappa0 + m
        an = self.a0 + 0.5 * m
        bn = self.b0 + 0.5 * ss + 0.5 * self.kappa0 * m * (rb - self.v0) ** 2 / kn
        mu = (self.kappa0 * self.v0 + m * rb) / kn
        return mu + stats.t.ppf(level, 2.0 * an) * np.sqrt(bn * (kn + 1.0) / (an * kn))

    def t_rule_theta(self, scale):
        """The same rule in the parametrization of teb.rules_extra.t_rule with this `scale`."""
        return (self.v0 / scale, -np.log(self.kappa0), np.log(self.a0), np.log(self.b0 / scale ** 2))

    def describe(self):
        return dict(v0=self.v0, kappa0=self.kappa0, a0=self.a0, b0=self.b0, loglik=self.loglik,
                    converged=self.converged)


def fit_lseb(res, gid, fit_rows, tau, maxiter=500) -> LocationScaleEB:
    """The four constants by the marginal likelihood of all the groups of the fit rows (L-BFGS-B in units of the
    standard deviation of the residuals, three starts of a0)."""
    n, mean, ss = group_stats(res, gid, fit_rows)
    scale = float(np.std(np.asarray(res, float)[np.asarray(fit_rows)])) or 1.0
    mz, sz = mean / scale, ss / scale ** 2
    multi = n >= 2
    dof = float((n[multi] - 1.0).sum())
    w_var = float(sz[multi].sum() / dof) if dof > 0 else 0.5
    w_var = max(w_var, 1e-6)
    b_var = max(float(np.var(mz)) - w_var * float(np.mean(1.0 / n)), 0.05)
    v0 = float(np.mean(mz))

    def obj(th):
        val = -np.sum(nig_log_marginal(n, mz, sz, th[0], np.exp(th[1]), np.exp(th[2]), np.exp(th[3])))
        return float(val) if np.isfinite(val) else 1e300

    bounds = [(-50.0, 50.0), (-12.0, 12.0), (np.log(0.05), np.log(1e4)), (-30.0, 30.0)]
    best = None
    for a0 in (1.5, 3.0, 30.0):
        th0 = np.array([v0, np.log(w_var / b_var), np.log(a0), np.log(w_var * (a0 - 1.0) + 1e-6)])
        th0 = np.clip(th0, [b[0] for b in bounds], [b[1] for b in bounds])
        r = minimize(obj, th0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=maxiter))
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    return LocationScaleEB(tau, th[0] * scale, np.exp(th[1]), np.exp(th[2]), np.exp(th[3]) * scale ** 2,
                           loglik=-float(best.fun), converged=bool(best.success))


# ------------------------------------------------------------------------------------------- NPMLE (g-modeling)
class NPMLELocationScale:
    """A discrete law of (location, scale) of the groups; the predictive of a new residual given a support is the
    mixture of N(mu_k, sig_k^2) with the posterior weights of the atoms."""

    name = "NPMLE"

    def __init__(self, tau, mu, sig, w, loglik=None, iters=None, keep=1e-9):
        w = np.asarray(w, float)
        sel = w > keep * w.max()
        self.tau = float(tau)
        self.mu, self.sig = np.asarray(mu, float)[sel], np.asarray(sig, float)[sel]
        self.logw = np.log(w[sel] / w[sel].sum())
        self.loglik, self.iters = loglik, iters

    def posterior_weights(self, R):
        R = _rows(R)
        m = R.shape[1]
        rb = R.mean(axis=1)
        ss = ((R - rb[:, None]) ** 2).sum(axis=1)
        ll = (self.logw[None, :] - m * np.log(self.sig)[None, :]
              - (ss[:, None] + m * (rb[:, None] - self.mu[None, :]) ** 2) / (2.0 * self.sig[None, :] ** 2))
        return np.exp(ll - logsumexp(ll, axis=1, keepdims=True))

    def predict(self, R, level=None, chunk=4000, iters=42):
        """Bisection on the predictive CDF inside the bracket of Cantelli's inequality: the quantile of level t of a
        law with mean mu and standard deviation sd lies in [mu - sd sqrt((1 - t) / t), mu + sd sqrt(t / (1 - t))]."""
        R = _rows(R)
        level = self.tau if level is None else float(level)
        out = np.empty(R.shape[0])
        for s0 in range(0, R.shape[0], chunk):
            P = self.posterior_weights(R[s0:s0 + chunk])
            mean = P @ self.mu
            sd = np.sqrt(np.sum(P * (self.sig[None, :] ** 2 + (self.mu[None, :] - mean[:, None]) ** 2), axis=1))
            pad = 1e-9 * (sd + np.abs(mean)) + 1e-300

            def cdf(q, P=P):
                return np.sum(P * ndtr((q[:, None] - self.mu[None, :]) / self.sig[None, :]), axis=1)

            out[s0:s0 + chunk] = _bisect(cdf, mean - sd * np.sqrt((1.0 - level) / level) * (1 + 1e-6) - pad,
                                         mean + sd * np.sqrt(level / (1.0 - level)) * (1 + 1e-6) + pad, level, iters)
        return out

    def describe(self):
        return dict(atoms=int(self.mu.size), loglik=self.loglik, iters=self.iters, groups=getattr(self, "groups", None),
                    mass_top10=float(np.sort(np.exp(self.logw))[::-1][:10].sum()))


def fit_npmle(res, gid, fit_rows, tau, n_mu=80, n_sig=20, max_groups=8000, max_iter=2000, tol=1e-10,
              rng=None) -> NPMLELocationScale:
    """EM for the weights of a grid of n_mu locations x n_sig scales (log-spaced), on at most `max_groups` groups of
    the fit rows drawn at random. The location grid spans the group means; the scale grid the within-group standard
    deviations of the groups with three rows or more (with a fallback on the overall standard deviation)."""
    rng = np.random.default_rng(0) if rng is None else rng
    n, mean, ss = group_stats(res, gid, fit_rows)
    if n.size > max_groups:
        sel = np.sort(rng.choice(n.size, max_groups, replace=False))
        n, mean, ss = n[sel], mean[sel], ss[sel]
    sd_all = float(np.std(np.asarray(res, float)[np.asarray(fit_rows)])) or 1.0
    lo, hi = np.quantile(mean, [0.001, 0.999])
    pad = 0.1 * (hi - lo) + 1e-6 * sd_all
    mu_g = np.linspace(lo - pad, hi + pad, int(n_mu))
    big = n >= 3
    if big.sum() >= 30:
        sw = np.sqrt(ss[big] / (n[big] - 1.0))
        s_lo = max(float(np.quantile(sw, 0.01)) / 2.0, 1e-3 * sd_all)
        s_hi = max(2.0 * float(np.quantile(sw, 0.99)), 2.0 * s_lo)
    else:
        s_lo, s_hi = 0.02 * sd_all, 2.0 * sd_all
    sig_g = np.geomspace(s_lo, s_hi, int(n_sig))
    MU, SIG = (a.ravel() for a in np.meshgrid(mu_g, sig_g))
    ll = (-n[:, None] * np.log(SIG)[None, :]
          - (ss[:, None] + n[:, None] * (mean[:, None] - MU[None, :]) ** 2) / (2.0 * SIG[None, :] ** 2))
    rowmax = ll.max(axis=1, keepdims=True)
    L = np.exp(ll - rowmax)
    del ll
    G, K = L.shape
    w = np.full(K, 1.0 / K)
    prev, it, cur = -np.inf, 0, -np.inf
    for it in range(1, int(max_iter) + 1):
        d = np.maximum(L @ w, 1e-300)
        w = w * (L.T @ (1.0 / d)) / G
        if it % 25 == 0:
            cur = float(np.mean(np.log(np.maximum(L @ w, 1e-300))))
            if cur - prev < tol * max(1.0, abs(cur)):
                break
            prev = cur
    loglik = float(np.sum(np.log(np.maximum(L @ w, 1e-300)) + rowmax[:, 0]) - 0.5 * np.log(2 * np.pi) * n.sum())
    head = NPMLELocationScale(tau, MU, SIG, w, loglik=loglik, iters=it)
    head.groups = int(G)
    return head


# ------------------------------------------------------------------------------------------------ for the harnesses
HEADS = ("ALDPRED", "LSEB", "NPMLE")


def fit_heads(res, gid, fit_rows, tau, ald=None, rng=None, which=HEADS, safe=False):
    """The heads of this module on the residuals `res` of one backbone (the same residuals for the support and the
    query). `ald` = (sigma, s2, intercept) of a fit of the working model already made on these residuals (the exact
    EB fit of teb.pipeline, or teb.heads_extra.teb_head); without it ALDPRED fits its own. Returns
    {name: (summary, description)}, where summary maps the row indices of the supports, an (E, m) array, to the
    predicted tau-quantile of the residual of the query. With safe=True a head that fails to fit gets summary None
    and the error in its description, and the others go on."""
    res = np.asarray(res, float)
    out = {}
    for name in which:
        if name not in HEADS:
            raise ValueError(f"unknown head {name}")
        t0 = time.time()
        try:
            if name == "ALDPRED":
                head = ALDPredictive(tau, *ald) if ald is not None else fit_ald(res, gid, fit_rows, tau)
            elif name == "LSEB":
                head = fit_lseb(res, gid, fit_rows, tau)
            else:
                head = fit_npmle(res, gid, fit_rows, tau, rng=rng)
        except Exception as exc:
            if not safe:
                raise
            out[name] = (None, dict(error=f"{type(exc).__name__}: {exc}", seconds=float(time.time() - t0)))
            continue
        desc = dict(head.describe(), seconds=float(time.time() - t0))
        out[name] = ((lambda S, h=head, a=res: h.predict(a[np.asarray(S)])), desc)
    return out
