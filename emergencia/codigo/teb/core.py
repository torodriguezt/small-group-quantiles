"""Exact asymmetric-Laplace x Gaussian random-intercept posterior, exact empirical Bayes fit,
TEB := (c, delta) selected by closed-form leave-one-out, and temperature selectors used as baselines.

Notation follows the manuscript: residuals r = y - x'beta, ALD scale sigma, prior variance s2,
prediction factor c (posterior computed at scale c*sigma), offset delta, level tau.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp, ndtr
from scipy.stats import norm

# ----------------------------------------------------------------------------------------------
# numerics
# ----------------------------------------------------------------------------------------------


def log_phi_diff(a, b):
    """Stable log(Phi(b) - Phi(a)) for a <= b elementwise; -inf when a == b."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    out = np.full(a.shape, -np.inf)
    m1 = b <= 0
    m2 = a >= 0
    m3 = ~(m1 | m2)
    with np.errstate(divide="ignore", invalid="ignore"):
        if m1.any():
            lb, la = log_ndtr(b[m1]), log_ndtr(a[m1])
            out[m1] = lb + np.log1p(-np.exp(la - lb))
        if m2.any():
            lb, la = log_ndtr(-a[m2]), log_ndtr(-b[m2])
            out[m2] = lb + np.log1p(-np.exp(la - lb))
        if m3.any():
            out[m3] = np.log(ndtr(b[m3]) - ndtr(a[m3]))
    return out


def check_loss(z, tau):
    z = np.asarray(z, float)
    return z * (tau - (z < 0))


def _pieces(Rs, tau, sigma, s2):
    """Mixture-of-truncated-normals posterior (Prop. 3.1) for G groups of equal size n.
    Rs: (G, n) residuals sorted along axis 1."""
    s = np.sqrt(s2)
    G, n = Rs.shape
    csum = np.concatenate([np.zeros((G, 1)), np.cumsum(Rs, axis=1)], axis=1)  # R_0..R_n
    k = np.arange(n + 1)
    mu = (s2 / sigma) * (n * tau - k)
    lo = np.concatenate([np.full((G, 1), -np.inf), Rs], axis=1)
    hi = np.concatenate([Rs, np.full((G, 1), np.inf)], axis=1)
    a = (lo - mu) / s
    b = (hi - mu) / s
    ld = log_phi_diff(a, b)
    logw = (csum - tau * csum[:, -1:]) / sigma + mu ** 2 / (2 * s2) + ld
    lse = logsumexp(logw, axis=1, keepdims=True)
    w = np.exp(logw - lse)
    ok = np.isfinite(ld)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        fa, fb = np.isfinite(a) & ok, np.isfinite(b) & ok
        ra = np.where(fa, np.exp(norm.logpdf(np.where(fa, a, 0.0)) - np.where(ok, ld, 0.0)), 0.0)
        rb = np.where(fb, np.exp(norm.logpdf(np.where(fb, b, 0.0)) - np.where(ok, ld, 0.0)), 0.0)
        aphi = np.where(fa, a * ra, 0.0)
        bphi = np.where(fb, b * rb, 0.0)
    m_k = np.where(ok, mu + s * (ra - rb), 0.0)
    v_k = np.where(ok, s2 * (1 + aphi - bphi - (ra - rb) ** 2), 0.0)
    return dict(w=w, mu=mu, lo=lo, hi=hi, ld=ld, ok=ok, m_k=m_k, v_k=v_k,
                lse=lse[:, 0], csum=csum, n=n, s=s, G=G)


def posterior(R, tau, sigma, s2, sorted_=False):
    """Exact posterior summaries for a (G, n) residual matrix (any order unless sorted_)."""
    R = np.atleast_2d(np.asarray(R, float))
    if R.shape[1] == 0:
        G = R.shape[0]
        z = np.zeros(G)
        return dict(M=z, var=np.full(G, s2), Eu2=np.full(G, s2), ES=z, logL=z, mode=z, p=np.zeros((G, 0)))
    Rs = R if sorted_ else np.sort(R, axis=1)
    P = _pieces(Rs, tau, sigma, s2)
    w, m_k, v_k, csum, n = P["w"], P["m_k"], P["v_k"], P["csum"], P["n"]
    k = np.arange(n + 1)
    M = np.sum(w * m_k, axis=1)
    Eu2 = np.sum(w * (v_k + m_k ** 2), axis=1)
    ES = np.sum(w * ((k - tau * n) * m_k + tau * csum[:, -1:] - csum), axis=1)
    logL = n * np.log(tau * (1 - tau) / sigma) + P["lse"]
    p_sorted = np.cumsum(w[:, ::-1], axis=1)[:, ::-1][:, 1:]  # P(u > r_(j)), j = 1..n
    mode = np.median(np.concatenate([Rs, np.broadcast_to(P["mu"], (Rs.shape[0], n + 1))], axis=1), axis=1)
    return dict(M=M, var=Eu2 - M ** 2, Eu2=Eu2, ES=ES, logL=logL, mode=mode, p_sorted=p_sorted, pieces=P)


def expected_check_new(P, r_new, tau):
    """E_post[rho_tau(r_new - u)] for one new residual per group, from _pieces output P."""
    w, mu, lo, hi, ld, ok, s = P["w"], P["mu"], P["lo"], P["hi"], P["ld"], P["ok"], P["s"]
    r = np.asarray(r_new, float)[:, None]
    M = np.sum(w * P["m_k"], axis=1)
    A = np.maximum(lo, r)
    alpha = (A - mu) / s
    beta_ = (hi - mu) / s
    valid = ok & (A < hi)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lpd = log_phi_diff(np.where(valid, alpha, 0.0), np.where(valid, beta_, 1.0))
        ldz = np.where(ok, ld, 0.0)
        prob = np.where(valid, np.exp(lpd - ldz), 0.0)
        fa = valid & np.isfinite(alpha)
        fb = valid & np.isfinite(beta_)
        pa = np.where(fa, np.exp(norm.logpdf(np.where(fa, alpha, 0.0)) - ldz), 0.0)
        pb = np.where(fb, np.exp(norm.logpdf(np.where(fb, beta_, 0.0)) - ldz), 0.0)
    part = np.where(valid, s * (pa - pb) + (mu - r) * prob, 0.0)  # E_k[(u - r)^+]
    Eplus = np.sum(w * part, axis=1)
    return tau * (r[:, 0] - M) + Eplus


# ----------------------------------------------------------------------------------------------
# grouped data
# ----------------------------------------------------------------------------------------------


class Groups:
    """Rows grouped by id and bucketed by group size, for vectorized exact computations."""

    def __init__(self, gid, rows=None):
        gid = np.asarray(gid)
        rows = np.arange(gid.size) if rows is None else np.asarray(rows)
        g = gid[rows]
        order = np.argsort(g, kind="stable")
        rows, g = rows[order], g[order]
        uniq, start, counts = np.unique(g, return_index=True, return_counts=True)
        self.size = dict(zip(uniq.tolist(), counts.tolist()))
        self.buckets = {}
        for n in np.unique(counts):
            sel = np.where(counts == n)[0]
            idx = rows[start[sel][:, None] + np.arange(n)[None, :]]
            self.buckets[int(n)] = dict(idx=idx, gids=uniq[sel])
        self.rows = rows
        self.N = rows.size
        self.G = uniq.size


def _chunks(nrows, ncols, max_elems=3_000_000):
    step = max(1, int(max_elems // max(ncols, 1)))
    for s0 in range(0, nrows, step):
        yield slice(s0, min(nrows, s0 + step))


# ----------------------------------------------------------------------------------------------
# exact empirical Bayes
# ----------------------------------------------------------------------------------------------


def eb_objective(theta, y, X, groups, tau):
    p = X.shape[1]
    beta, lsig, ls2 = theta[:p], theta[p], theta[p + 1]
    sigma, s2 = np.exp(lsig), np.exp(ls2)
    r = y - X @ beta
    ll = 0.0
    gb = np.zeros(p)
    gsig = 0.0
    gs2 = 0.0
    for n, bk in groups.buckets.items():
        idx = bk["idx"]
        for sl in _chunks(idx.shape[0], n + 1):
            I = idx[sl]
            R = r[I]
            order = np.argsort(R, axis=1)
            Rs = np.take_along_axis(R, order, axis=1)
            po = posterior(Rs, tau, sigma, s2, sorted_=True)
            ll += po["logL"].sum()
            p_orig = np.empty_like(Rs)
            np.put_along_axis(p_orig, order, po["p_sorted"], axis=1)
            wgt = (tau - p_orig).ravel() / sigma
            gb += X[I.ravel()].T @ wgt
            gsig += np.sum(-n + po["ES"] / sigma)
            gs2 += np.sum((po["Eu2"] - s2) / (2 * s2))
    return -ll, -np.concatenate([gb, [gsig, gs2]])


def fit_eb(y, X, groups, tau, beta0=None, sigma0=None, s20=None, maxiter=500):
    """Exact EB: maximize sum_g log L_g(beta, sigma, s2) with analytic gradients (Lemma A.3(i))."""
    p = X.shape[1]
    if beta0 is None:
        from .baselines import qr_fit
        beta0 = qr_fit(X[groups.rows], y[groups.rows], tau)
    r0 = y[groups.rows] - X[groups.rows] @ beta0
    if sigma0 is None:
        sigma0 = max(np.mean(check_loss(r0, tau)), 1e-3)
    if s20 is None:
        s20 = max(np.var(r0) / 2, 1e-3)
    th0 = np.concatenate([beta0, [np.log(sigma0), np.log(s20)]])
    res = minimize(eb_objective, th0, args=(y, X, groups, tau), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, gtol=1e-7, ftol=1e-12))
    th = res.x
    return dict(beta=th[:p], sigma=float(np.exp(th[p])), s2=float(np.exp(th[p + 1])),
                loglik=-res.fun, converged=res.success, nit=res.nit)


# ----------------------------------------------------------------------------------------------
# group statistics, leave-one-out
# ----------------------------------------------------------------------------------------------


def group_stat(r, groups, tau, sigma, s2, stat="mean"):
    """Posterior mean (or mode) of each group effect from all its rows in `groups`. Returns dict gid->value."""
    out = {}
    for n, bk in groups.buckets.items():
        R = r[bk["idx"]]
        vals = np.empty(R.shape[0])
        for sl in _chunks(R.shape[0], n + 1):
            po = posterior(R[sl], tau, sigma, s2)
            vals[sl] = po["M"] if stat == "mean" else po["mode"]
        out.update(zip(bk["gids"].tolist(), vals.tolist()))
    return out


def loo_matrix(R):
    """(G, n) -> (G*n, n-1): row (g, i) holds the residuals of group g without i."""
    G, n = R.shape
    keep = np.array([[j for j in range(n) if j != i] for i in range(n)])  # (n, n-1)
    return R[:, keep].reshape(G * n, n - 1)


def loo_residuals(r, groups, tau, sigma, s2, stat="mean", rows_out=False):
    """Closed-form LOO residuals e_gi = r_gi - stat(r_{g,-i}) at fixed hyperparameters, groups with n>=2.
    Returns e, m (= n_g - 1) and optionally the row index of each term."""
    E, Mm, Rw = [], [], []
    for n, bk in groups.buckets.items():
        if n < 2:
            continue
        idx = bk["idx"]
        R = r[idx]
        Rl = loo_matrix(R)
        vals = np.empty(Rl.shape[0])
        for sl in _chunks(Rl.shape[0], n):
            po = posterior(Rl[sl], tau, sigma, s2)
            vals[sl] = po["M"] if stat == "mean" else po["mode"]
        E.append(R.ravel() - vals)
        Mm.append(np.full(R.size, n - 1))
        Rw.append(idx.ravel())
    e, m, rw = np.concatenate(E), np.concatenate(Mm), np.concatenate(Rw)
    return (e, m, rw) if rows_out else (e, m)


C_GRID = 2.0 ** (np.arange(-4, 15) / 2.0)  # the paper's grid C (0.25 ... 128)


def select_c_delta(r, groups, tau, sigma, s2, grid=C_GRID, weights=None, stat="mean"):
    """TEB: choose (c, delta) minimizing the closed-form LOO pinball criterion (eq. 4).
    weights: None (paper) or 'group' (each group counts once: weight 1/n_g).
    stat='mode' gives the same selection for the posterior mode, i.e. an additive group embedding trained
    with pinball loss whose weight decay (lambda = c*sigma/s2) and offset are tuned by leave-one-out."""
    rows = []
    for c in grid:
        e, m = loo_residuals(r, groups, tau, c * sigma, s2, stat=stat)
        w = np.ones_like(e) if weights is None else 1.0 / (m + 1.0)
        d = weighted_quantile(e, w, tau)
        risk = np.sum(w * check_loss(e - d, tau)) / np.sum(w)
        rows.append((risk, c, d))
    risk, c, d = min(rows)
    return dict(c=c, delta=d, risk=risk, path=rows)


def weighted_quantile(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w) / np.sum(w)
    return float(x[min(np.searchsorted(cw, q), x.size - 1)])


# ----------------------------------------------------------------------------------------------
# size-specific offsets (Mondrian analogue for TEB, from LOO)
# ----------------------------------------------------------------------------------------------

DEFAULT_BINS = ((1, 1), (2, 2), (3, 3), (4, 7), (8, np.inf))


def bin_of(m, bins=DEFAULT_BINS):
    m = np.asarray(m)
    out = np.full(m.shape, -1)
    for j, (lo, hi) in enumerate(bins):
        out[(m >= lo) & (m <= hi)] = j
    return out


def binned_quantiles(res, sizes, tau, bins=DEFAULT_BINS, min_count=50, fallback=None):
    """tau-quantile of residuals per size bin; sparse bins are merged into the next smaller bin."""
    b = bin_of(sizes, bins)
    counts = np.array([np.sum(b == j) for j in range(len(bins))])
    target = list(range(len(bins)))
    for j in range(len(bins) - 1, -1, -1):  # merge large sparse bins downward
        if counts[j] < min_count and j > 0:
            target[j] = target[j - 1]
            counts[j - 1] += counts[j]
    for j in range(len(bins)):  # resolve chains
        t = j
        while target[t] != t:
            t = target[t]
        target[j] = t
    glob = float(np.quantile(res, tau)) if fallback is None else fallback
    q = {}
    for j in range(len(bins)):
        sel = np.isin(b, [i for i in range(len(bins)) if target[i] == target[j]])
        q[j] = float(np.quantile(res[sel], tau)) if sel.sum() >= 10 else glob
    return q


# ----------------------------------------------------------------------------------------------
# temperature selectors from generalized Bayes (baselines)
# ----------------------------------------------------------------------------------------------


def hall_sheather_bandwidth(n, tau, alpha=0.05):
    x0 = norm.ppf(tau)
    f0 = norm.pdf(x0)
    return n ** (-1 / 3) * norm.ppf(1 - alpha / 2) ** (2 / 3) * ((1.5 * f0 ** 2) / (2 * x0 ** 2 + 1)) ** (1 / 3)


def sparsity_density(res, tau):
    """f(q_tau) of the residuals by the Hall-Sheather difference quotient (Koenker 2005, Sec. 3.4)."""
    n = res.size
    h = hall_sheather_bandwidth(n, tau)
    lo, hi = max(tau - h, 1.0 / n), min(tau + h, 1 - 1.0 / n)
    sp = (np.quantile(res, hi) - np.quantile(res, lo)) / (hi - lo)
    return 1.0 / sp


def cstar_information_matching(r, groups, tau, sigma, s2, nmin_list=(10, 5, 3), min_resid=200):
    """c* = tau(1-tau) / (sigma f(q_tau)): information matching (Holmes & Walker 2017; Lyddon et al. 2019)
    in one dimension. f(q_tau) is the Hall-Sheather sparsity estimate on residuals centred at their group
    median, pooled over groups with n_g >= nmin (the largest nmin with >= min_resid residuals). Centring at
    the median rather than at the fitted tau-quantile avoids the pile-up of zero residuals at the quantile
    (for tau=0.95 and n_g <= 19 the fitted quantile is the group maximum)."""
    for nmin in nmin_list:
        res = []
        for n, bk in groups.buckets.items():
            if n >= nmin:
                R = r[bk["idx"]]
                res.append((R - np.median(R, axis=1, keepdims=True)).ravel())
        res = np.concatenate(res) if res else np.array([])
        if res.size >= min_resid or nmin == nmin_list[-1]:
            f = sparsity_density(res, tau)
            return dict(c=tau * (1 - tau) / (sigma * f), f=f, nmin=nmin, nres=res.size)


def safebayes_c(r, groups, tau, sigma, s2, grid=C_GRID, n_perm=3, seed=0, eta_max=1.0):
    """R-SafeBayes (Grunwald 2012; Grunwald & van Ommen 2017) for the learning rate eta = 1/c:
    minimize the cumulative posterior-expected check loss of each group's observations taken in random
    order (prequential), with the hyperparameters held fixed. Restricted to eta <= eta_max (c >= 1/eta_max)."""
    rng = np.random.default_rng(seed)
    cand = [c for c in grid if c >= 1.0 / eta_max]
    perms = {}
    for n, bk in groups.buckets.items():
        if n >= 2:
            perms[n] = [np.argsort(rng.random(bk["idx"].shape), axis=1) for _ in range(n_perm)]
    scores = []
    for c in cand:
        tot = 0.0
        for n, bk in groups.buckets.items():
            if n < 2:
                continue
            R = r[bk["idx"]]
            for pm in perms[n]:
                Rp = np.take_along_axis(R, pm, axis=1)
                for i in range(1, n):
                    P = _pieces(np.sort(Rp[:, :i], axis=1), tau, c * sigma, s2)
                    tot += expected_check_new(P, Rp[:, i], tau).sum()
        scores.append((tot / n_perm, c))
    best = min(scores)
    return dict(c=best[1], path=scores)


# ----------------------------------------------------------------------------------------------
# prediction helpers
# ----------------------------------------------------------------------------------------------


def predict_teb(X_new, gid_new, fit, stat_by_group, delta=0.0, delta_by_row=None):
    """x'beta + delta + M_g (0 for unseen groups)."""
    M = np.array([stat_by_group.get(g, 0.0) for g in np.asarray(gid_new).tolist()])
    d = delta if delta_by_row is None else delta_by_row
    return X_new @ fit["beta"] + d + M
