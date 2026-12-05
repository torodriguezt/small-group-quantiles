"""Everything that is fitted on the other folds, and the group summaries ("scorers") built from it.

`fit_fold` receives the rows of the groups of the fit folds and returns, for every method, a Scorer: the pair
(query residual, summary of the support). The raw prediction error of a method for a query row q of a group
with support rows S is

    score = qres(m)[q] - summ(S),          m = number of support rows,

and the method's prediction is  y_q - score + (size offset).  Every scorer is a fixed function once the other
folds are given, which is all the coverage guarantee needs.

Methods
  pooled    pooled quantile regression, no group information
  OS        order statistic r_(ceil(tau m)) of the support (the "locked" posterior mode)
  MODE_EB   exact posterior mode at the empirical Bayes scales
  MODE      exact posterior mode, temperature chosen by leave-one-out
  EB        exact posterior mean at the empirical Bayes scales
  TEB       exact posterior mean, one temperature by leave-one-out (method of v0.4)
  BLUP      Gaussian mixed model: shrunken mean of its residuals
  2STEP     quantile regression of y on [x, leave-one-out shrunken group mean]
  FAM_A     trained family on the residuals of the exact EB fit at level tau            (channel A)
  FAM_B     trained family; support summarized on mixed-model residuals, query scored
            with the fixed part of 2STEP                                                (channel B)
  FAM       per size class, FAM_A or FAM_B, whichever has the smaller leave-one-out loss on the fit folds
  STACK     per size, quantile regression on [shrunken mean, TEB mean, L-scale]          (extras)
  AURORA      per size, linear quantile regression on the order statistics of the support  (extras)
  AURORA_KNN  per size, k-nearest-neighbour quantile of the held-out rows, with distances
              between sorted supports                                                      (extras)

AURORA and AURORA_KNN are the method of Ignatiadis, Saha, Sun and Muralidharan (JASA 2023) -- regress a held-out
replicate on the order statistics of the others -- with the pinball loss in place of the squared loss, so that
the target is the predictive quantile instead of the posterior mean. Their paper analyses the linear version
("Auroral") and the k-nearest-neighbour version for the mean; the quantile versions here are our adaptation and
serve as the nonparametric competitors of the trained family.

Status: the logic is the one run on 29 Nov 2026 (prototypes/codigo/real_final.py). AURORA, AURORA_KNN, the
linear branch of the family and the use of size classes in the m-shot path are new and have not been executed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np

from .baselines import lmm_fit, qr_smooth
from .core import C_GRID, Groups, fit_eb, loo_residuals
from .crossfit import select_c_sizeoffsets, size_class
from .episodes import episode_index, forecast_time
from .family import post_mean, post_mode, teb_start, train_family
from .stats import check_loss


@dataclass
class Scorer:
    name: str
    qres: Callable[[int], np.ndarray]            # support size -> per-row array of query residuals
    summ: Callable[[np.ndarray], np.ndarray]     # (B, m) row indices of the supports -> (B,) summaries

    def score(self, S_idx, q_idx):
        S_idx = np.asarray(S_idx)
        return self.qres(S_idx.shape[1])[np.asarray(q_idx)] - self.summ(S_idx)


def l_scale(R):
    """Sample L-scale (second L-moment) of each row; zero for a single observation."""
    R = np.atleast_2d(np.asarray(R, float))
    m = R.shape[1]
    if m < 2:
        return np.zeros(R.shape[0])
    Rs = np.sort(R, axis=1)
    return Rs @ (2.0 * np.arange(1, m + 1) - m - 1.0) / (m * (m - 1.0))


class KNNQuantile:
    """Quantile version of Aurora with k nearest neighbours: the prediction for a support is the tau-quantile of
    the held-out rows of the k training supports closest to it (Euclidean distance between sorted supports)."""

    def __init__(self, S_sorted, q, tau, k):
        from scipy.spatial import cKDTree
        self.q = np.asarray(q, float)
        self.k = int(min(max(int(k), 1), self.q.size))
        self.tau = float(tau)
        self.tree = cKDTree(np.asarray(S_sorted, float))

    def predict(self, S_sorted):
        S_sorted = np.atleast_2d(np.asarray(S_sorted, float))
        _, idx = self.tree.query(S_sorted, k=self.k)
        idx = np.asarray(idx).reshape(S_sorted.shape[0], -1)
        return np.quantile(self.q[idx], self.tau, axis=1)


def fit_knn_quantile(S_sorted, q, g, tau, rng, ks=(10, 25, 50, 100, 200, 400, 800)):
    """KNNQuantile with k chosen on a held-out fifth of the GROUPS (episodes of one group share rows, so the
    split is by group label g). The chosen k is rescaled to the full sample."""
    S_sorted, q, g = np.asarray(S_sorted, float), np.asarray(q, float), np.asarray(g)
    default = max(10, int(np.sqrt(q.size)))
    ug, inv = np.unique(g, return_inverse=True)
    held = (rng.random(ug.size) < 0.2)[inv]
    n_fit = int((~held).sum())
    if held.sum() < 20 or n_fit < 50:
        return KNNQuantile(S_sorted, q, tau, default)
    best = None
    for k in ks:
        if k > n_fit:
            break
        e = q[held] - KNNQuantile(S_sorted[~held], q[~held], tau, k).predict(S_sorted[held])
        loss = float(np.mean(check_loss(e - np.quantile(e, tau), tau)))
        if best is None or loss < best[0]:
            best = (loss, k)
    k = default if best is None else int(round(best[1] * q.size / n_fit))
    return KNNQuantile(S_sorted, q, tau, k)


def select_c_mode(r, groups, tau, sigma, s2, grid=2.0 ** np.arange(-6, 11), mbar=5):
    """Temperature of the posterior mode by the leave-one-out criterion with one offset per size class."""
    best = None
    for c in grid:
        e, mm = loo_residuals(r, groups, tau, c * sigma, s2, stat="mode")
        if e.size == 0:
            return 1.0
        cls = size_class(mm, mbar)
        tot = 0.0
        for k in np.unique(cls):
            ek = e[cls == k]
            tot += check_loss(ek - np.quantile(ek, tau), tau).sum()
        if best is None or tot < best[0]:
            best = (tot, float(c))
    return best[1]


def fit_fold(y, X, gid, fit_groups, tau, sizes, rng, static=False, use_eb=True, extras=False,
             cap=30, max_per_m=3000, maxit_eb=400) -> Tuple[Dict[str, Scorer], dict]:
    """Fit every method on the rows in `fit_groups` (a list with the row indices of each group of the fit folds).

    sizes   support sizes for which episodes are built by subsampling (one random (m+1)-subset per group)
    static  also use the plain leave-one-out episodes of groups whose size minus one is not in `sizes`
            (needed when supports at prediction time are whole groups, as in the simulation)
    use_eb  run the exact EB fit at level tau (methods OS, MODE*, EB, TEB, FAM_A, STACK need it)
    extras  also fit STACK and AURORA (only for the support sizes in `sizes`)
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    gid = np.asarray(gid)
    fit_groups = [np.asarray(r) for r in fit_groups if len(r) > 0]
    fit_rows = np.concatenate(fit_groups)
    sizes = tuple(int(m) for m in sizes)

    # ---- fixed parts
    beta_q = qr_smooth(X[fit_rows], y[fit_rows], tau)             # pooled, level tau
    rq = y - X @ beta_q
    lf = lmm_fit(y, X, gid, fit_rows)                             # Gaussian mixed model (level-free)
    rl = y - X @ lf["beta"]
    gam = float(lf["gamma"])

    def shrink(m):
        return m * gam / (1.0 + m * gam)

    # two-step: quantile regression on [x, leave-one-out shrunken group mean of the mixed-model residuals]
    _, inv, nn = np.unique(gid[fit_rows], return_inverse=True, return_counts=True)
    Sg = np.bincount(inv, weights=rl[fit_rows], minlength=nn.size)
    mo = nn[inv] - 1
    enc = shrink(mo) * np.where(mo > 0, (Sg[inv] - rl[fit_rows]) / np.maximum(mo, 1), 0.0)
    a2 = qr_smooth(np.column_stack([X[fit_rows], enc]), y[fit_rows], tau)
    r2 = y - X @ a2[:-1]
    coef2 = float(a2[-1])

    # ---- leave-one-out episodes on the fit folds (row indices)
    ep = episode_index([r for r in fit_groups if r.size >= 2], rng, small_m=sizes, loo_other=static, cap=cap,
                       max_per_m=max_per_m, time=forecast_time(X))

    sc: Dict[str, Scorer] = {}
    sc["pooled"] = Scorer("pooled", lambda m: rq, lambda S: np.zeros(np.asarray(S).shape[0]))
    sc["BLUP"] = Scorer("BLUP", lambda m: rl, lambda S: shrink(S.shape[1]) * rl[S].mean(axis=1))
    sc["2STEP"] = Scorer("2STEP", lambda m: r2, lambda S: coef2 * shrink(S.shape[1]) * rl[S].mean(axis=1))

    # ---- channel B of the family: level-free support, query scored with the two-step fixed part
    scale_l = float(np.std(rl[fit_rows]))
    fam_b = train_family({m: (rl[S], r2[q]) for m, (S, q) in ep.items()}, tau, scale_l, rng=rng)
    sc["FAM_B"] = Scorer("FAM_B", lambda m: r2, lambda S: fam_b.predict(rl[S]))

    info = dict(tau=float(tau), n_fit_rows=int(fit_rows.size), n_fit_groups=len(fit_groups), gamma=gam,
                coef_2step=coef2, episodes={int(m): int(q.size) for m, (S, q) in ep.items()},
                fam_b=fam_b.describe(), scale_b=fam_b.scale)

    fam_a = None
    if use_eb:
        groups = Groups(gid, fit_rows)
        eb = fit_eb(y, X, groups, tau, beta0=beta_q, maxiter=maxit_eb)
        ra = y - X @ eb["beta"]
        sig, s2 = float(eb["sigma"]), float(eb["s2"])
        c_teb = float(select_c_sizeoffsets(ra, groups, tau, sig, s2, C_GRID, 5)["c"])
        c_mode = select_c_mode(ra, groups, tau, sig, s2)

        def os_summ(S):
            m = S.shape[1]
            k = min(max(int(np.ceil(tau * m)), 1), m)
            return np.sort(ra[S], axis=1)[:, k - 1]

        sc["OS"] = Scorer("OS", lambda m: ra, os_summ)
        sc["MODE_EB"] = Scorer("MODE_EB", lambda m: ra, lambda S: post_mode(ra[S], tau, sig, s2))
        sc["MODE"] = Scorer("MODE", lambda m: ra, lambda S: post_mode(ra[S], tau, c_mode * sig, s2))
        sc["EB"] = Scorer("EB", lambda m: ra, lambda S: post_mean(ra[S], tau, sig, s2))
        sc["TEB"] = Scorer("TEB", lambda m: ra, lambda S: post_mean(ra[S], tau, c_teb * sig, s2))

        # ---- channel A of the family: residuals of the exact EB fit at level tau
        scale_a = float(np.std(ra[fit_rows]))
        fam_a = train_family({m: (ra[S], ra[q]) for m, (S, q) in ep.items()}, tau, scale_a,
                             starts=[teb_start(scale_a if scale_a > 0 else 1.0, sig, s2, c_teb)], rng=rng)
        sc["FAM_A"] = Scorer("FAM_A", lambda m: ra, lambda S: fam_a.predict(ra[S]))

        # ---- selection of the channel per size class by leave-one-out loss on the fit folds
        pick = {j: ("A" if fam_a.rules[j].loss <= fam_b.rules[j].loss else "B")
                for j in fam_a.rules if j in fam_b.rules}

        def use_a(m):
            return pick.get(fam_a.class_for(m), "A") == "A"

        sc["FAM"] = Scorer("FAM", lambda m: ra if use_a(m) else r2,
                           lambda S: fam_a.predict(ra[S]) if use_a(S.shape[1]) else fam_b.predict(rl[S]))
        info.update(sigma=sig, s2=s2, c_teb=c_teb, c_mode=float(c_mode), eb_converged=bool(eb["converged"]),
                    fam_a=fam_a.describe(), scale_a=fam_a.scale, pick={int(j): p for j, p in pick.items()})
    else:
        sc["FAM"] = Scorer("FAM", lambda m: r2, lambda S: fam_b.predict(rl[S]))
        info.update(pick={int(j): "B" for j in fam_b.rules})

    if extras:
        aurora, knn, stack = {}, {}, {}
        for m in sizes:
            if m not in ep:
                continue
            S, q = ep[m]
            # Aurora-style: a held-out row regressed on the order statistics of the others, with pinball loss
            sorted_support = np.sort(rl[S], axis=1)
            aurora[m] = qr_smooth(np.column_stack([np.ones(q.size), sorted_support]), r2[q], tau)
            knn[m] = fit_knn_quantile(sorted_support, r2[q], gid[q], tau, rng)
            if use_eb:
                F = [np.ones(q.size), shrink(m) * rl[S].mean(axis=1), post_mean(ra[S], tau, c_teb * sig, s2)]
                if m >= 2:
                    F.append(l_scale(rl[S]))
                stack[m] = qr_smooth(np.column_stack(F), ra[q], tau)

        def aurora_summ(S):
            co = aurora[S.shape[1]]
            return co[0] + np.sort(rl[S], axis=1) @ co[1:]

        sc["AURORA"] = Scorer("AURORA", lambda m: r2, aurora_summ)
        sc["AURORA_KNN"] = Scorer("AURORA_KNN", lambda m: r2,
                                  lambda S: knn[S.shape[1]].predict(np.sort(rl[S], axis=1)))
        if use_eb:
            def stack_summ(S):
                m = S.shape[1]
                F = [np.ones(S.shape[0]), shrink(m) * rl[S].mean(axis=1), post_mean(ra[S], tau, c_teb * sig, s2)]
                if m >= 2:
                    F.append(l_scale(rl[S]))
                return np.column_stack(F) @ stack[m]

            sc["STACK"] = Scorer("STACK", lambda m: ra, stack_summ)
        info.update(extras_sizes=sorted(int(m) for m in aurora), knn_k={int(m): int(v.k) for m, v in knn.items()})
    return sc, info
