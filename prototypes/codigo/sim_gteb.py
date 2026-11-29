"""Simulation: the ALD posterior mean with ALL its hyperparameters trained episodically per size class ("gTEB"),
under the same cross-fitted size-conformal layer, seeds, folds and subsets as cf_compare.py (so the rows are
paired with TEB / BLUP / two-step in cf_main_2reps.jsonl).

Usage: python sim_gteb.py <code dir> <designs> <taus> <reps> <out.jsonl> [workers]
"""
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

CODE = sys.argv[1]
sys.path.insert(0, CODE)
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench_sim import PROBS, SIZES, simulate  # noqa: E402
from teb.core import C_GRID, Groups, check_loss, fit_eb, loo_matrix  # noqa: E402
from teb.crossfit import select_c_sizeoffsets  # noqa: E402
import fslib  # noqa: E402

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
    extra = []
    for v in range(V):
        fit_rows = train_rows[train_fold != v]
        fit_groups = [rows_of[g] for g in uniq.tolist() if fold_of[g] != v]
        base, resid, summ, info = method_fit(fit_rows, fit_groups, seed + v)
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
            rng = np.random.default_rng([seed, v, m])
            idx = np.stack([rng.choice(rows_of[g], size=m + 1, replace=False) for g in cand])
            deltas[m] = fslib.conformal_offset(y[idx[:, m]] - base[idx[:, m]] - summ(resid[idx[:, :m]]), tau)
        uncal = [m for m in ms if m > 0 and Gm.get(m, 0) < min_cal]
        d_pool = 0.0
        if uncal:
            by_size = defaultdict(list)
            for g, n in zip(fold_groups, sizes_v):
                if n >= max(min(uncal) + 1, 2):
                    by_size[int(n)].append(rows_of[g])
            scores = []
            for n, lst in by_size.items():
                I = np.stack(lst)
                scores.append((y[I] - base[I]).ravel() - summ(loo_matrix(resid[I])))
            d_pool = fslib.conformal_offset(np.concatenate(scores), tau)
        for m in ms:
            idx = np.where(rows_v & (test_m == m))[0]
            ug, inv = np.unique(test_g[idx], return_inverse=True)
            Mg = summ(np.stack([resid[rows_of[g]] for g in ug.tolist()]))[inv]
            q[idx] = base[test_rows[idx]] + Mg + (deltas[m] if m in deltas else d_pool)
    return q, extra


def make_fit(y, X, gid, tau):
    warm = dict(beta0=None, sigma0=None, s20=None)

    def fit(fit_rows, fit_groups, seed):
        groups = Groups(gid, fit_rows)
        eb = fit_eb(y, X, groups, tau, **warm)
        warm.update(beta0=eb["beta"], sigma0=eb["sigma"], s20=eb["s2"])
        r = y - X @ eb["beta"]
        sel = select_c_sizeoffsets(r, groups, tau, eb["sigma"], eb["s2"], C_GRID, 5)
        scale = float(np.std(r[fit_rows]))
        rng = np.random.default_rng(seed)
        ep = fslib.episodes(r, fit_groups, rng, max_per_m=3000)
        starts = fslib.default_starts(scale, eb["sigma"], eb["s2"], sel["c"])
        thetas, deltas = {}, {}
        for j, (lo, hi) in enumerate(fslib.CLASSES):
            ms = [m for m in ep if lo <= m <= hi]
            ft = fslib.fit_family(ep, ms, tau, scale, starts)
            if ft is not None:
                thetas[j] = ft["theta"]
                deltas[j] = ft["delta"]
        teb_theta = np.array(starts[0])

        def summ(R):
            # the rule carries the intercept trained on the fit folds, so the conformal offsets (and the pooled
            # offset shared by sizes with few calibration groups) are corrections around zero for every class
            j = fslib.class_of(R.shape[1])
            return fslib.rule(R, tau, thetas.get(j, teb_theta), scale) + deltas.get(j, 0.0)

        return X @ eb["beta"], r, summ, dict(c_teb=float(sel["c"]), scale=scale,
                                             thetas={int(k): [float(x) for x in v] for k, v in thetas.items()})

    return fit


def one(task, V=5, min_cal=100):
    design, tau, rep = task
    seed = 700000 + 1000 * rep + int(round(100 * tau)) + 7919 * BASE_DESIGNS.index(design)      # as cf_compare.py
    d = simulate(design, tau, G=2000, seed=seed)
    y, X, gid, qtrue = d["y"], d["X"], d["gid"], d["q"]
    train, test = np.where(~d["is_test"])[0], np.where(d["is_test"])[0]
    rng = np.random.default_rng(seed + 5)
    G = d["n_g"].size
    fold_of = dict(zip(range(G), (rng.permutation(G) % V).tolist()))
    size_test = d["n_g"][gid[test]]
    t0 = time.time()
    q, extra = run_cf(make_fit(y, X, gid, tau), y, gid, train, test, tau, fold_of, V, min_cal, seed)
    cover = y[test] <= q
    cov_by = {int(n): float(cover[size_test == n].mean()) for n in SIZES}
    loss = check_loss(y[test] - q, tau) - check_loss(y[test] - qtrue[test], tau)
    return dict(design=design, tau=tau, rep=rep, seed=seed, excess=float(100 * loss.mean()),
                cal=float(sum(p * abs(cov_by[int(n)] - tau) for n, p in zip(SIZES, PROBS))), cov_by=cov_by,
                ex_by={int(n): float(100 * loss[size_test == n].mean()) for n in SIZES}, info=extra,
                secs=time.time() - t0)


if __name__ == "__main__":
    designs, taus, reps, outfile = sys.argv[2].split(","), [float(t) for t in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    tasks = [(d, t, k) for k in range(reps) for d in designs for t in taus]
    with Pool(workers) as pool, open(outfile, "a") as fh:
        for res in pool.imap_unordered(one, tasks, chunksize=1):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            th = res["info"][0]["thetas"]
            print(f"{res['design']:12s} tau={res['tau']:<5} rep={res['rep']} ({res['secs']:5.1f}s) gTEB: ex={res['excess']:.2f} "
                  f"cal={res['cal']:.3f} | fold-0 (b, log s, log kappa) by class: "
                  + " ".join(f"{k}:({v[0]:+.1f},{v[1]:+.1f},{v[2]:+.1f})" for k, v in sorted(th.items())), flush=True)
