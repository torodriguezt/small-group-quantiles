"""Does the size-conditional conformal layer of v0.4 (Section 4 / Theorem 4.3) need the ALD posterior mean?

One generic cross-fitted wrapper (folds of groups, one subsampled score per held-out group, conformal rank
per training size m, pooled honest-LOO offset for sizes with < min_cal calibration groups) is applied to
three group summaries that are all closed-form given global parameters fitted on the other folds:

  TEB   exact ALD posterior mean at temperature c (the paper's method; project code for fit and c)
  BLUP  Gaussian LMM: x'beta_lmm + shrunken group mean of the residuals
  ENC   two-step: Gaussian LMM, then linear quantile regression on [x, shrunken group mean]

The proof of Theorem 4.3 only needs the score map to be fixed given the other folds, so all three have the
same finite-sample guarantee. Same folds and the same random (m+1)-subsets for every method.

Usage: python cf_compare.py <code dir> <designs> <taus> <reps> <out.jsonl>
  designs: normal, skewed_het, group_scale, t3, or inf:<b> (normal design with v_g shifted by b*(log n_g - mean))
"""
import json
import sys
import time
from collections import defaultdict

import numpy as np

CODE = sys.argv[1]
sys.path.insert(0, CODE)
from bench_sim import PROBS, SIZES, simulate  # noqa: E402
from teb.baselines import lmm_fit, qr_fit  # noqa: E402
from teb.core import C_GRID, Groups, check_loss, fit_eb, loo_matrix  # noqa: E402
from teb.crossfit import conformal_offset, post_mean, select_c_sizeoffsets  # noqa: E402

BASE_DESIGNS = ["normal", "skewed_het", "group_scale", "t3"]


def run_cf(method_fit, y, gid, train_rows, test_rows, tau, fold_of, V, min_cal, seed):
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
    q = np.full(test_rows.size, np.nan)
    exact = np.zeros(test_rows.size, bool)
    extra = []
    for v in range(V):
        fit_rows = train_rows[train_fold != v]
        base, resid, summ, info = method_fit(fit_rows)
        extra.append(info)
        fold_groups = [g for g in uniq.tolist() if fold_of[g] == v]
        sizes_v = np.array([ntr[g] for g in fold_groups], dtype=int)
        rows_v = test_fold == v
        ms = [int(m) for m in np.unique(test_m[rows_v])]
        deltas, Gm = {}, {}
        for m in ms:
            cand = [g for g, n in zip(fold_groups, sizes_v) if n >= m + 1]
            Gm[m] = len(cand)
            if len(cand) < min_cal:
                continue
            rng = np.random.default_rng([seed, v, m])            # same subsets for every method
            idx = np.stack([rng.choice(rows_of[g], size=m + 1, replace=False) for g in cand])
            s = y[idx[:, m]] - base[idx[:, m]] - (summ(resid[idx[:, :m]]) if m > 0 else 0.0)
            deltas[m] = conformal_offset(s, tau)
        uncal = [m for m in ms if m > 0 and Gm.get(m, 0) < min_cal]
        d_pool = 0.0
        if uncal:
            m_lo = min(uncal)
            by_size = defaultdict(list)
            for g, n in zip(fold_groups, sizes_v):
                if n >= max(m_lo + 1, 2):
                    by_size[int(n)].append(rows_of[g])
            scores = []
            for n, lst in by_size.items():
                I = np.stack(lst)
                scores.append((y[I] - base[I]).ravel() - summ(loo_matrix(resid[I])))
            d_pool = conformal_offset(np.concatenate(scores), tau)
        for m in ms:
            idx = np.where(rows_v & (test_m == m))[0]
            ug, inv = np.unique(test_g[idx], return_inverse=True)
            Mg = summ(np.stack([resid[rows_of[g]] for g in ug.tolist()]))[inv]
            q[idx] = base[test_rows[idx]] + Mg + (deltas[m] if m in deltas else d_pool)
            exact[idx] = m in deltas
    return q, test_m, exact, extra


def make_methods(y, X, gid, tau):
    p = X.shape[1]
    warm = dict(beta0=None, sigma0=None, s20=None)

    def fit_teb(fit_rows):
        groups = Groups(gid, fit_rows)
        eb = fit_eb(y, X, groups, tau, **warm)
        warm.update(beta0=eb["beta"], sigma0=eb["sigma"], s20=eb["s2"])
        r = y - X @ eb["beta"]
        sel = select_c_sizeoffsets(r, groups, tau, eb["sigma"], eb["s2"], C_GRID, 5)
        sig, s2 = sel["c"] * eb["sigma"], eb["s2"]
        return X @ eb["beta"], r, (lambda R: post_mean(R, tau, sig, s2)), dict(c=sel["c"])

    def lmm_parts(fit_rows):
        lf = lmm_fit(y, X, gid, fit_rows)
        gam = lf["gamma"]
        shrink_mean = lambda R: (R.shape[1] * gam / (1 + R.shape[1] * gam)) * R.mean(axis=1)
        return lf, gam, y - X @ lf["beta"], shrink_mean

    def fit_blup(fit_rows):
        lf, gam, r, shrink_mean = lmm_parts(fit_rows)
        return X @ lf["beta"], r, shrink_mean, dict(gamma=gam)

    def fit_enc(fit_rows):
        lf, gam, r, shrink_mean = lmm_parts(fit_rows)
        g = gid[fit_rows]
        uniq, inv, n = np.unique(g, return_inverse=True, return_counts=True)
        S = np.bincount(inv, weights=r[fit_rows], minlength=uniq.size)
        m = n[inv] - 1
        mean_others = np.where(m > 0, (S[inv] - r[fit_rows]) / np.maximum(m, 1), 0.0)
        enc_train = m * gam / (1 + m * gam) * mean_others
        coef = qr_fit(np.column_stack([X[fit_rows], enc_train]), y[fit_rows], tau)
        return X @ coef[:p], r, (lambda R: coef[p] * shrink_mean(R)), dict(gamma=gam, coef_enc=float(coef[p]))

    return dict(TEB=fit_teb, BLUP=fit_blup, ENC=fit_enc)


def one(design, tau, rep, V=5, min_cal=100):
    if design.startswith("inf:"):
        b = float(design.split(":")[1])
        base_design = "normal"
    else:
        b, base_design = 0.0, design
    seed = 700000 + 1000 * rep + int(round(100 * tau)) + 7919 * BASE_DESIGNS.index(base_design)
    d = simulate(base_design, tau, G=2000, seed=seed)
    y, X, gid, qtrue = d["y"].copy(), d["X"], d["gid"], d["q"].copy()
    if b != 0.0:                                       # informative group size: effect depends on the size
        ln = np.log(d["n_g"])
        shift = b * (ln - ln.mean())
        y += shift[gid]
        qtrue += shift[gid]
    train, test = np.where(~d["is_test"])[0], np.where(d["is_test"])[0]
    rng = np.random.default_rng(seed + 5)
    G = d["n_g"].size
    fold_of = dict(zip(range(G), (rng.permutation(G) % V).tolist()))
    size_test = d["n_g"][gid[test]]
    out = dict(design=design, tau=tau, rep=rep, seed=seed)
    ref = check_loss(y[test] - qtrue[test], tau)
    for name, fit in make_methods(y, X, gid, tau).items():
        t0 = time.time()
        q, m, exact, extra = run_cf(fit, y, gid, train, test, tau, fold_of, V, min_cal, seed)
        cover = (y[test] <= q)
        cov_by = {int(n): float(cover[size_test == n].mean()) for n in SIZES}
        cal = float(sum(p * abs(cov_by[int(n)] - tau) for n, p in zip(SIZES, PROBS)))
        loss = check_loss(y[test] - q, tau) - ref
        ex_by = {int(n): float(100 * loss[size_test == n].mean()) for n in SIZES}
        out[name] = dict(excess=float(100 * loss.mean()), cal=cal, cov_by=cov_by, ex_by=ex_by,
                         share_exact=float(exact.mean()), secs=time.time() - t0,
                         info=[{k: float(v) for k, v in e.items()} for e in extra])
    return out


if __name__ == "__main__":
    designs = sys.argv[2].split(",")
    taus = [float(t) for t in sys.argv[3].split(",")]
    reps = int(sys.argv[4])
    outfile = sys.argv[5]
    with open(outfile, "a") as fh:
        for rep in range(reps):
            for design in designs:
                for tau in taus:
                    t0 = time.time()
                    res = one(design, tau, rep)
                    fh.write(json.dumps(res) + "\n")
                    fh.flush()
                    print(f"{design:12s} tau={tau:<5} rep={rep} ({time.time() - t0:5.1f}s) | "
                          + " | ".join(f"{k}: ex={res[k]['excess']:.2f} cal={res[k]['cal']:.3f}"
                                       for k in ("TEB", "BLUP", "ENC")), flush=True)
