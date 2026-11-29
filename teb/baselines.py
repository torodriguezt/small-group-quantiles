"""Baselines: linear quantile regression, Gaussian LMM (ML) with predictive quantile, two-step encoded
quantile regression, and cross-validated global / Mondrian (per group size) recalibration shifts."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import csr_matrix, hstack, identity
from scipy.stats import norm

from .core import DEFAULT_BINS, binned_quantiles, bin_of


def qr_fit(X, y, tau):
    """Linear quantile regression by linear programming (HiGHS)."""
    N, p = X.shape
    c = np.concatenate([np.zeros(p), tau * np.ones(N), (1 - tau) * np.ones(N)])
    I = identity(N, format="csr")
    A = hstack([csr_matrix(X), I, -I], format="csr")
    bounds = [(None, None)] * p + [(0, None)] * (2 * N)
    res = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:p]


# ---------------------------------------------------------------- Gaussian linear mixed model (ML)


def _group_sums(gid, rows, X, y):
    g = gid[rows]
    uniq, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    Sx = np.zeros((uniq.size, X.shape[1]))
    np.add.at(Sx, inv, X[rows])
    Sy = np.bincount(inv, weights=y[rows], minlength=uniq.size)
    return uniq, inv, counts, Sx, Sy


def lmm_fit(y, X, gid, rows=None):
    """Random-intercept Gaussian LMM by profile maximum likelihood over gamma = s2 / sig2e."""
    rows = np.arange(y.size) if rows is None else np.asarray(rows)
    Xr, yr = X[rows], y[rows]
    uniq, inv, n, Sx, Sy = _group_sums(gid, rows, X, y)
    XtX, Xty, yty = Xr.T @ Xr, Xr.T @ yr, yr @ yr
    N = rows.size

    def profile(lg):
        gam = np.exp(lg)
        wg = gam / (1 + n * gam)
        A = XtX - (Sx * wg[:, None]).T @ Sx
        bvec = Xty - (Sx * (wg * Sy)[:, None]).sum(axis=0)
        # lstsq instead of solve: identical when X has full rank; minimum-norm solution when a rare dummy is absent
        # from the fit rows (some Airbnb folds), where solve failed or returned huge coefficients
        beta = np.linalg.lstsq(A, bvec, rcond=1e-10)[0]
        Sr = Sy - Sx @ beta
        rss = yty - 2 * beta @ Xty + beta @ XtX @ beta - np.sum(wg * Sr ** 2)
        sig2e = rss / N
        nll = 0.5 * N * np.log(sig2e) + 0.5 * np.sum(np.log1p(n * gam))
        return nll, beta, sig2e

    res = minimize_scalar(lambda lg: profile(lg)[0], bounds=(-12, 8), method="bounded",
                          options=dict(xatol=1e-6))
    _, beta, sig2e = profile(res.x)
    gam = np.exp(res.x)
    return dict(beta=beta, sig2e=sig2e, s2=gam * sig2e, gamma=gam)


def lmm_group_posterior(y, X, gid, fit, rows):
    """BLUP and posterior variance of each group intercept from the rows in `rows`."""
    uniq, inv, n, Sx, Sy = _group_sums(gid, rows, X, y)
    rbar = (Sy - Sx @ fit["beta"]) / n
    shrink = n * fit["gamma"] / (1 + n * fit["gamma"])
    blup = shrink * rbar
    pvar = fit["sig2e"] * fit["gamma"] / (1 + n * fit["gamma"])
    return dict(zip(uniq.tolist(), blup.tolist())), dict(zip(uniq.tolist(), pvar.tolist()))


def lmm_predict_quantile(X_new, gid_new, fit, blup, pvar, tau):
    """tau-quantile of the Gaussian posterior predictive N(x'b + u_hat, sig2e + Var(u | y))."""
    g = np.asarray(gid_new).tolist()
    b = np.array([blup.get(k, 0.0) for k in g])
    v = np.array([pvar.get(k, fit["s2"]) for k in g])
    return X_new @ fit["beta"] + b + norm.ppf(tau) * np.sqrt(fit["sig2e"] + v)


# ---------------------------------------------------------------- two-step "encoded" baseline


def encoded_fit(y, X, gid, rows, tau):
    """Gaussian LMM for the mean, then quantile regression on [X, enc], where enc is the leave-one-out
    shrunken group mean of the LMM residuals (no self-leakage for training rows)."""
    lf = lmm_fit(y, X, gid, rows)
    r = y - X @ lf["beta"]
    g = gid[rows]
    uniq, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    S = np.bincount(inv, weights=r[rows], minlength=uniq.size)
    n_i = n[inv]
    m = n_i - 1
    mean_others = np.where(m > 0, (S[inv] - r[rows]) / np.maximum(m, 1), 0.0)
    enc_train = m * lf["gamma"] / (1 + m * lf["gamma"]) * mean_others
    coef = qr_fit(np.column_stack([X[rows], enc_train]), y[rows], tau)
    full_enc = dict(zip(uniq.tolist(), (n * lf["gamma"] / (1 + n * lf["gamma"]) * S / n).tolist()))
    return dict(coef=coef, enc=full_enc)


def encoded_predict(X_new, gid_new, ef):
    enc = np.array([ef["enc"].get(k, 0.0) for k in np.asarray(gid_new).tolist()])
    return np.column_stack([X_new, enc]) @ ef["coef"]


# ---------------------------------------------------------------- cross-validated recalibration


def cv_shift_tables(fit_predict, y, gid, train_rows, tau, n_folds=5, seed=0, bins=DEFAULT_BINS,
                    min_count=50):
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, n_folds, size=train_rows.size)
    R, S = [], []
    for k in range(n_folds):
        fit_rows, hold = train_rows[folds != k], train_rows[folds == k]
        uniq, cnt = np.unique(gid[fit_rows], return_counts=True)
        cnt_map = dict(zip(uniq.tolist(), cnt.tolist()))
        sz = np.array([cnt_map.get(g, 0) for g in gid[hold].tolist()])
        hold, sz = hold[sz > 0], sz[sz > 0]
        if hold.size == 0:
            continue
        pred = fit_predict(fit_rows, hold)
        R.append(y[hold] - pred)
        S.append(sz)
    R, S = np.concatenate(R), np.concatenate(S)
    glob = float(np.quantile(R, tau))
    mond = binned_quantiles(R, S, tau, bins=bins, min_count=min_count, fallback=glob)
    return dict(global_shift=glob, mondrian=mond, n_res=R.size)


def apply_mondrian(pred, test_sizes, table, bins=DEFAULT_BINS):
    b = bin_of(test_sizes, bins)
    return pred + np.array([table["mondrian"].get(int(j), table["global_shift"]) for j in b])


# ---------------------------------------------------------------- smoothed quantile regression (v0.5)


def qr_smooth(F, y, tau, eps_rel=0.02, maxiter=4000):
    """Linear quantile regression with a smoothed check loss, rho(e) = tau*e + eps*softplus(-e/eps), solved by
    L-BFGS. It replaces the linear program of `qr_fit` when N or p is large (the LP needs minutes beyond ~20k
    rows). eps = eps_rel times the interquartile range of y, so the bias is a small fraction of the scale and is
    absorbed by the size offsets that every method receives afterwards. Columns are rescaled internally; a
    constant column (the intercept) is left as it is."""
    from scipy.optimize import minimize
    from scipy.special import expit

    F = np.asarray(F, float)
    y = np.asarray(y, float)
    sd = F.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = F / sd
    eps = eps_rel * (np.quantile(y, 0.75) - np.quantile(y, 0.25) + 1e-12)

    def f(b):
        e = y - Z @ b
        z = -e / eps
        sp = np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))
        return np.mean(tau * e + eps * sp), -(Z.T @ (tau - expit(z))) / e.size

    x0 = np.linalg.lstsq(Z, y, rcond=None)[0]
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, gtol=1e-7, ftol=1e-12))
    return res.x / sd
