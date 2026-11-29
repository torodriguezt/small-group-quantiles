"""Diagnostics for v0.4.

scale_bounds      Theorem 3.6 at an empirical Bayes fit: self-consistency (a) and the bounds of (b) with
                  nu = 0, nu_g = m_g^+ = max(r_(n_g), 0) (v0.4) and nu_g = r_(n_g) (v0.3, often void).
informative_size  Is the law of a group's observations related to its size (Assumption 4.2(ii))?
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .core import Groups, check_loss, posterior

SIZE_BINS = ((1, 1), (2, 2), (3, 3), (4, 7), (8, np.inf))


def _bin_label(lo, hi):
    return f"{lo}" if lo == hi else (f"{lo}+" if not np.isfinite(hi) else f"{lo}-{int(hi)}")


def scale_bounds(r, gid, rows, tau, sigma, s2):
    """r: residuals y - x'beta_hat at the EB fit; rows: training rows; (sigma, s2): EB estimates.
    Returns the quantities of Theorem 3.6(a)-(b). Each bound B satisfies sigma_hat <= B when kappa > 0."""
    g = Groups(gid, rows)
    N, G = g.N, g.G
    ES = Eu2 = S0 = Splus = Smax = mp2 = rm2 = 0.0
    npos = 0
    for n, bk in g.buckets.items():
        R = r[bk["idx"]]
        po = posterior(R, tau, sigma, s2)
        ES += po["ES"].sum()
        Eu2 += po["Eu2"].sum()
        rmax = R.max(axis=1)
        mplus = np.maximum(rmax, 0.0)
        S0 += check_loss(R, tau).sum()
        Splus += ((1 - tau) * (mplus[:, None] - R)).sum()
        Smax += ((1 - tau) * (rmax[:, None] - R)).sum()
        mp2 += (mplus ** 2).sum()
        rm2 += (rmax ** 2).sum()
        npos += int((rmax > 0).sum())
    kappa = lambda ssq: 1 - G / (2 * N) * (1 + ssq / (G * s2))
    k0, kp, km = kappa(0.0), kappa(mp2), kappa(rm2)
    B0 = (S0 / N) / k0
    Bp = (Splus / N) / kp if kp > 0 else np.inf
    Bm = (Smax / N) / km if km > 0 else np.inf
    return dict(N=N, G=G, G_over_N=G / N, sigma=sigma, s2=s2,
                mean_EgS=ES / N, mean_Egu2=Eu2 / G,                  # (a): should equal sigma, s2
                train_check_loss=S0 / N,
                kappa_0=k0, kappa_mplus=kp, kappa_rmax=km,
                bound_0=B0, bound_mplus=Bp, bound_rmax=Bm,
                share_groups_positive_max=npos / G)


def informative_size(r, gid, rows, bins=SIZE_BINS, seed=0, qs=(0.05, 0.5, 0.95)):
    """r: residuals of a fit WITHOUT group effects (e.g. pooled regression). For each size class:
    number of groups; quantiles of ONE random residual per group (its marginal law should not depend on the
    size under Assumption 4.2(ii)); mean of the group-mean residual with its standard error; median
    within-group spread (groups with n >= 2). Kruskal-Wallis tests across classes for the random
    residual, the group mean and the within-group spread; OLS slope of the group mean on log(size).

    v0.5: the within-group spread is |r_a - r_b| / sqrt(2) for ONE random pair of rows of the group. The sample
    standard deviation of all n rows (used in v0.4) has a law that depends on n even when the group law does
    not, so a test across size classes rejected with probability one under the null. The spread of a random
    pair has the same law at every size under the null. (The test on group means compares locations; the
    variance of a group mean still depends on n, so read it together with the slope.)"""
    rng = np.random.default_rng(seed)
    g = Groups(gid, rows)
    one, gmean, gsd, size = [], [], [], []
    for n, bk in g.buckets.items():
        R = r[bk["idx"]]
        ar = np.arange(R.shape[0])
        one.append(R[ar, rng.integers(0, n, R.shape[0])])
        gmean.append(R.mean(axis=1))
        if n >= 2:
            a = rng.integers(0, n, R.shape[0])
            b = (a + 1 + rng.integers(0, n - 1, R.shape[0])) % n          # a different row, uniformly
            gsd.append(np.abs(R[ar, a] - R[ar, b]) / np.sqrt(2.0))
        else:
            gsd.append(np.full(R.shape[0], np.nan))
        size.append(np.full(R.shape[0], n))
    one, gmean, gsd, size = map(np.concatenate, (one, gmean, gsd, size))
    table, groups_one, groups_mean, groups_sd = [], [], [], []
    for lo, hi in bins:
        sel = (size >= lo) & (size <= hi)
        if sel.sum() == 0:
            continue
        row = dict(size=_bin_label(lo, hi), groups=int(sel.sum()))
        for qq in qs:
            row[f"q{int(100 * qq):02d}_one"] = float(np.quantile(one[sel], qq))
        row["mean_gmean"] = float(gmean[sel].mean())
        row["se_gmean"] = float(gmean[sel].std(ddof=1) / np.sqrt(sel.sum())) if sel.sum() > 1 else np.nan
        sd_ok = sel & np.isfinite(gsd)
        row["median_within_sd"] = float(np.median(gsd[sd_ok])) if sd_ok.any() else np.nan
        table.append(row)
        groups_one.append(one[sel])
        groups_mean.append(gmean[sel])
        if sd_ok.sum() > 1:
            groups_sd.append(gsd[sd_ok])
    kw_one = stats.kruskal(*groups_one) if len(groups_one) > 1 else None
    kw_mean = stats.kruskal(*groups_mean) if len(groups_mean) > 1 else None
    kw_sd = stats.kruskal(*groups_sd) if len(groups_sd) > 1 else None
    slope = stats.linregress(np.log(size), gmean)
    return dict(table=table,
                kruskal_one_residual=(kw_one.statistic, kw_one.pvalue) if kw_one else None,
                kruskal_group_mean=(kw_mean.statistic, kw_mean.pvalue) if kw_mean else None,
                kruskal_within_sd=(kw_sd.statistic, kw_sd.pvalue) if kw_sd else None,
                slope_gmean_logsize=(slope.slope, slope.stderr, slope.pvalue))
