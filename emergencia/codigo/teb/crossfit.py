"""Cross-fitting over groups and size-specific conformal offsets: TEB as defined in v0.4
(Section 4 and Algorithm 1 of main.tex). Built on the core functions of this package.

For fold v, everything used to predict a group of fold v is computed without the data of fold v:
  * (beta, sigma, s2) by exact EB on the other folds,
  * the temperature c by the closed-form LOO criterion (eq. 2) on the other folds, with one offset per
    size class (not a single global offset),
  * the offset for groups with m training rows from fold v itself: every fold-v group with >= m+1
    training rows gives ONE score (random (m+1)-subset, one held out, predicted from the other m);
    delta_m is the ceil(tau (G_m + 1))-th smallest score (Theorem 4.3, finite-sample coverage).
"""
from __future__ import annotations

import numpy as np

from .core import C_GRID, Groups, check_loss, fit_eb, loo_residuals, posterior


def conformal_offset(scores, tau):
    """ceil(tau (K+1))-th smallest score; +inf if that rank exceeds K (Lemma A.11 of v0.4)."""
    s = np.sort(np.asarray(scores, float).ravel())
    K = s.size
    j = int(np.ceil(tau * (K + 1)))
    return np.inf if j > K else float(s[j - 1])


def theoretical_coverage(G, tau):
    """Exact expected coverage ceil(tau (G+1)) / (G+1) for continuous scores (1 when the offset is +inf)."""
    G = np.asarray(G, float)
    return np.minimum(np.ceil(tau * (G + 1)) / (G + 1), 1.0)


def post_mean(R, tau, sigma, s2, max_elems=3_000_000):
    R = np.atleast_2d(np.asarray(R, float))
    if R.shape[1] == 0:
        return np.zeros(R.shape[0])
    out = np.empty(R.shape[0])
    step = max(1, max_elems // (R.shape[1] + 1))
    for i in range(0, R.shape[0], step):
        out[i:i + step] = posterior(R[i:i + step], tau, sigma, s2)["M"]
    return out


def size_class(m, mbar):
    m = np.asarray(m)
    return np.where(m <= mbar, m, mbar + 1)


def select_c_sizeoffsets(r, groups, tau, sigma, s2, grid=C_GRID, mbar=5):
    """Eq. (2) of v0.4: c minimizing the closed-form LOO pinball loss, with one offset per size class
    (m = 1..mbar, and one pooled class above mbar). Ties go to the smallest c."""
    best = None
    for c in grid:
        e, m = loo_residuals(r, groups, tau, c * sigma, s2)
        cls = size_class(m, mbar)
        tot, deltas = 0.0, {}
        for k in np.unique(cls):
            ek = np.sort(e[cls == k])
            d = ek[max(int(np.ceil(tau * ek.size)), 1) - 1]
            deltas[int(k)] = float(d)
            tot += check_loss(ek - d, tau).sum()
        risk = tot / e.size
        if best is None or risk < best[0] - 1e-12:
            best = (risk, float(c), deltas)
    return dict(c=best[1], risk=best[0], deltas=best[2])


def loo_criterion_fixed(r, groups, tau, sigma, s2, c, deltas, mbar=5):
    """Value of criterion (2) at a FIXED temperature and fixed class offsets (Proposition A.12)."""
    e, m = loo_residuals(r, groups, tau, c * sigma, s2)
    cls = size_class(m, mbar)
    d = np.array([deltas.get(int(k), 0.0) for k in cls])
    return float(np.mean(check_loss(e - d, tau)))


def teb_crossfit(y, X, gid, train_rows, test_rows, tau, V=5, grid=C_GRID, mbar_select=5,
                 m_cal="auto", min_cal=100, variant="subsample", seed=0):
    """TEB of v0.4. Returns test predictions q, the training size m of each test row's group, the number
    of calibration groups G behind its offset (-1 = pooled offset, not covered by Theorem 4.3) and the fold.

    m_cal: 'auto' -> calibrate sizes with >= min_cal calibration groups in the fold;
           'all'  -> calibrate every size with >= 1 calibration group (offset may be +inf).
    variant: 'subsample' (groups with >= m+1 rows; Theorem 4.3) or 'exact' (groups with exactly m+1 rows),
             or a tuple of both (shared fits; results per variant in out['by_variant']).
    """
    rng = np.random.default_rng(seed)
    gid = np.asarray(gid)
    train_rows, test_rows = np.asarray(train_rows), np.asarray(test_rows)
    labels = np.unique(np.concatenate([gid[train_rows], gid[test_rows]]))
    perm = labels[rng.permutation(labels.size)]
    fold_of = dict(zip(perm.tolist(), (np.arange(labels.size) % V).tolist()))

    tr_g = gid[train_rows]
    order = np.argsort(tr_g, kind="stable")
    tr_sorted, g_sorted = train_rows[order], tr_g[order]
    uniq, start, cnt = np.unique(g_sorted, return_index=True, return_counts=True)
    rows_of = {g: tr_sorted[s:s + c] for g, s, c in zip(uniq.tolist(), start, cnt)}
    ntr = dict(zip(uniq.tolist(), cnt.tolist()))

    test_g = gid[test_rows]
    test_m = np.array([ntr.get(g, 0) for g in test_g.tolist()])
    test_fold = np.array([fold_of[g] for g in test_g.tolist()])
    train_fold = np.array([fold_of[g] for g in tr_g.tolist()])

    variants = (variant,) if isinstance(variant, str) else tuple(variant)
    # per variant: q (policy m_cal), q_all (exact offset wherever >= 1 calibration group), q_auto (exact
    # offset only with >= min_cal groups), G (groups behind the offset, -1 = pooled), G_avail
    per_var = {var: dict(q=np.full(test_rows.size, np.nan), q_all=np.full(test_rows.size, np.nan),
                         q_auto=np.full(test_rows.size, np.nan), G=np.full(test_rows.size, -1),
                         G_avail=np.zeros(test_rows.size, dtype=int)) for var in variants}
    info = []
    warm = dict(beta0=None, sigma0=None, s20=None)
    for v in range(V):
        fit_rows = train_rows[train_fold != v]
        groups = Groups(gid, fit_rows)
        eb = fit_eb(y, X, groups, tau, **warm)
        warm = dict(beta0=eb["beta"], sigma0=eb["sigma"], s20=eb["s2"])
        r = y - X @ eb["beta"]
        sel = select_c_sizeoffsets(r, groups, tau, eb["sigma"], eb["s2"], grid, mbar_select)
        sig, s2 = sel["c"] * eb["sigma"], eb["s2"]

        fold_groups = [g for g in uniq.tolist() if fold_of[g] == v]
        sizes_v = np.array([ntr[g] for g in fold_groups], dtype=int)
        rows_v = test_fold == v
        ms = np.unique(test_m[rows_v])
        offs = {}
        for var in variants:
            deltas, Gm = {}, {}
            for m in ms.tolist():
                if var == "subsample":
                    cand = [g for g, n in zip(fold_groups, sizes_v) if n >= m + 1]
                elif var == "exact":
                    cand = [g for g, n in zip(fold_groups, sizes_v) if n == m + 1]
                else:
                    raise ValueError(var)
                Gm[m] = len(cand)
                if len(cand) == 0:
                    continue
                Rm = np.empty((len(cand), m + 1))
                for t, g in enumerate(cand):
                    Rm[t] = r[rng.choice(rows_of[g], size=m + 1, replace=False)]
                scores = Rm[:, m] - post_mean(Rm[:, :m], tau, sig, s2)
                deltas[m] = conformal_offset(scores, tau)
            offs[var] = (deltas, Gm)
        # pooled offset for the sizes left uncalibrated (paper: "the leave-one-out offset of the pooled class
        # beyond m-bar"): honest LOO residuals of the fold-v groups that predict from at least m_lo rows, where
        # m_lo is the smallest test size without enough calibration groups under the practical policy.
        Gm0 = offs[variants[0]][1]
        uncal = [m for m in ms.tolist() if m > 0 and Gm0.get(m, 0) < min_cal]
        m_lo = min(uncal) if uncal else 1
        big = [g for g, n in zip(fold_groups, sizes_v) if n >= max(m_lo + 1, 2)]
        if not big:
            big = [g for g, n in zip(fold_groups, sizes_v) if n >= 2]
        if big:
            e_v, _ = loo_residuals(r, Groups(gid, np.concatenate([rows_of[g] for g in big])), tau, sig, s2)
            d_pool = conformal_offset(e_v, tau)
        else:
            d_pool = sel["deltas"].get(mbar_select + 1, 0.0)
        for m in ms.tolist():
            idx = np.where(rows_v & (test_m == m))[0]
            if m == 0:
                Mg = np.zeros(idx.size)
            else:
                ug, inv = np.unique(test_g[idx], return_inverse=True)
                Rg = np.stack([r[rows_of[g]] for g in ug.tolist()])
                Mg = post_mean(Rg, tau, sig, s2)[inv]
            base = X[test_rows[idx]] @ eb["beta"] + Mg
            for var in variants:
                deltas, Gm = offs[var]
                o = per_var[var]
                use_all = m in deltas                              # >= 1 calibration group
                use_auto = m in deltas and Gm[m] >= min_cal
                o["q_all"][idx] = base + (deltas[m] if use_all else d_pool)
                o["q_auto"][idx] = base + (deltas[m] if use_auto else d_pool)
                o["G_avail"][idx] = Gm[m]
                if m_cal == "all":
                    o["q"][idx], o["G"][idx] = o["q_all"][idx], (Gm[m] if use_all else -1)
                else:
                    o["q"][idx], o["G"][idx] = o["q_auto"][idx], (Gm[m] if use_auto else -1)
        info.append(dict(fold=v, c=sel["c"], sigma=eb["sigma"], s2=eb["s2"],
                         offsets={var: offs[var] for var in variants}, d_pool=d_pool,
                         converged=bool(eb["converged"])))
    first = per_var[variants[0]]
    return dict(q=first["q"], q_all=first["q_all"], q_auto=first["q_auto"], G=first["G"],
                G_avail=first["G_avail"], m=test_m, fold=test_fold, by_variant=per_var, info=info,
                min_cal=min_cal)
