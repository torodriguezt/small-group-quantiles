"""Evaluation harnesses.

run_mshot   real data, "m-shot" task: for a group with at least m + 1 rows, predict one of them (query) from m
            others (support). Folds of groups; everything global is fitted on the other folds; in the test fold
            the groups are split in two halves and each half receives the conformal offset of the other one.
            Calibration and test tuples come from the same population, so the coverage bound needs no
            assumption on group sizes (Proposition "m-shot coverage" of the v0.5 note).

run_static  simulation with a fixed train/test split, as in v0.4: supports are all the training rows of the
            group; offsets come from one random (m+1)-subset per held-out group (Theorem 4.3 of v0.4), and from
            the pooled leave-one-out scores for the sizes with fewer than `min_cal` calibration groups.

Status: both loops follow code that was run on 29 Nov 2026 (real_final.py and sim_gteb.py of
prototypes/codigo); the versions here use the Scorer interface and have not been executed.
"""
from __future__ import annotations

import time

import numpy as np

from .episodes import fold_setup, forecast_time, group_rows, in_time_order, loo_index
from .pipeline import fit_fold
from .stats import check_loss, conformal_offset, split_adjust

DEFAULT_SIZES = (1, 2, 3, 5, 10)


def _log(msg, verbose):
    if verbose:
        print(msg, flush=True)


def run_mshot(y, X, gid, tau, seed, V=4, reps=10, sizes=DEFAULT_SIZES, cap=30, min_groups=40, use_eb=True,
              extras=True, verbose=True, name="data"):
    """m-shot benchmark of every scorer of `fit_fold` for one level and one assignment of folds.

    Returns (summary, arrays). `arrays` holds, for each support size m: the labels of the tested groups (g_m)
    and group-level matrices with one column per method: mean pinball loss after the size offset (L_m), mean
    coverage after the offset (C_m) and mean coverage of the raw prediction (R_m)."""
    t0 = time.time()
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    gid = np.asarray(gid)
    labels, rows_all = group_rows(gid)
    G = len(rows_all)
    fold, capped = fold_setup(rows_all, seed, V, cap)
    t_fc = forecast_time(X)                      # forecast episodes: the latest row drawn is the query
    acc = {m: dict(g=[], smean=[], srange=[], raw={}, adj={}) for m in sizes}
    infos, names = [], None
    for v in range(V):
        fit_groups = [capped[j] for j in range(G) if fold[j] != v]
        scorers, info = fit_fold(y, X, gid, fit_groups, tau, sizes, np.random.default_rng([int(seed), v, 1]),
                                 static=False, use_eb=use_eb, extras=extras, cap=cap)
        info["fold"] = v
        infos.append(info)
        names = list(scorers) if names is None else names
        _log(f"[{name}] tau={tau} seed={seed} fold {v + 1}/{V} fitted ({time.time() - t0:.0f}s) "
             f"pick={info.get('pick')}", verbose)
        test = [j for j in range(G) if fold[j] == v]
        for m in sizes:
            cand = [j for j in test if rows_all[j].size >= m + 1]
            if len(cand) < min_groups:
                continue
            for rep in range(reps):
                er = np.random.default_rng([int(seed), v, int(m), rep])
                idx = in_time_order(np.stack([er.choice(rows_all[j], m + 1, replace=False) for j in cand]), t_fc)
                S, q = idx[:, :m], idx[:, m]
                half = er.permutation(len(cand)) % 2
                for nm in names:
                    s = scorers[nm].score(S, q)
                    acc[m]["raw"].setdefault(nm, []).append(s)
                    acc[m]["adj"].setdefault(nm, []).append(split_adjust(s, half, tau))
                acc[m]["g"].append(np.asarray(cand))
                acc[m]["smean"].append(scorers["pooled"].qres(m)[S].mean(axis=1))
                acc[m]["srange"].append(np.ptp(scorers["pooled"].qres(m)[S], axis=1))
    summary = dict(name=name, tau=float(tau), seed=int(seed), V=int(V), reps=int(reps), sizes=[int(m) for m in sizes],
                   methods=names, rows=int(y.size), groups=int(G), p=int(X.shape[1]), folds=infos, by_m={},
                   seconds=None)
    arrays = dict(methods=np.array(names))
    for m in sizes:
        if not acc[m]["g"]:
            continue
        g = np.concatenate(acc[m]["g"])
        smean = np.concatenate(acc[m]["smean"])
        ug, inv = np.unique(g, return_inverse=True)
        cnt = np.bincount(inv).astype(float)
        ter = np.quantile(smean, [1 / 3, 2 / 3])
        tsel = [smean <= ter[0], (smean > ter[0]) & (smean <= ter[1]), smean > ter[1]]
        L = np.empty((ug.size, len(names)))
        C = np.empty_like(L)
        R = np.empty_like(L)
        cell = dict(groups=int(ug.size), episodes=int(g.size), loss={}, cov={}, raw_cov={}, cov_by_tercile={})
        if m >= 2:              # since 3 Dec 2026 (night): coverage by third of the dispersion of the support, its range
            srange = np.concatenate(acc[m]["srange"])            # in the residuals of the pooled fit
            ters = np.quantile(srange, [1 / 3, 2 / 3])
            rsel = [srange <= ters[0], (srange > ters[0]) & (srange <= ters[1]), srange > ters[1]]
            cell["cov_by_spread"] = {}
        for k, nm in enumerate(names):
            raw = np.concatenate(acc[m]["raw"][nm])
            adj = np.concatenate(acc[m]["adj"][nm])
            loss = check_loss(adj, tau)
            L[:, k] = np.bincount(inv, weights=loss) / cnt
            C[:, k] = np.bincount(inv, weights=(adj <= 0).astype(float)) / cnt
            R[:, k] = np.bincount(inv, weights=(raw <= 0).astype(float)) / cnt
            cell["loss"][nm] = float(loss.mean())
            cell["cov"][nm] = float(np.mean(adj <= 0))
            cell["raw_cov"][nm] = float(np.mean(raw <= 0))
            cell["cov_by_tercile"][nm] = [float(np.mean(adj[t] <= 0)) if t.any() else float("nan") for t in tsel]
            if m >= 2:
                cell["cov_by_spread"][nm] = [float(np.mean(adj[t] <= 0)) if t.any() else float("nan") for t in rsel]
        summary["by_m"][int(m)] = cell
        arrays[f"g_{m}"] = labels[ug]
        arrays[f"L_{m}"] = L
        arrays[f"C_{m}"] = C
        arrays[f"R_{m}"] = R
    summary["seconds"] = float(time.time() - t0)
    return summary, arrays


def run_static(y, X, gid, train_rows, test_rows, tau, seed, qtrue=None, V=5, min_cal=100, sizes=DEFAULT_SIZES,
               use_eb=True, cap=30, verbose=False):
    """Cross-fitted evaluation with a fixed train/test split (the protocol of Section 4 of v0.4).

    qtrue: true conditional quantile of every row (simulations); the reported loss is then the excess pinball
    loss over it. Returns dict(methods={name: metrics}, folds=[info...]) where metrics has the mean (excess)
    loss, the coverage and (excess) loss by number of training rows, and the size-weighted calibration error."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    gid = np.asarray(gid)
    train_rows = np.asarray(train_rows)
    test_rows = np.asarray(test_rows)
    labels, rows_tr = group_rows(gid[train_rows])
    rows_of = {lab: train_rows[r] for lab, r in zip(labels.tolist(), rows_tr)}
    ntr = {lab: int(r.size) for lab, r in rows_of.items()}
    rng = np.random.default_rng([int(seed), 5])
    all_labels = np.unique(np.concatenate([labels, np.unique(gid[test_rows])]))
    fold_of = dict(zip(all_labels[rng.permutation(all_labels.size)].tolist(),
                       (np.arange(all_labels.size) % V).tolist()))
    test_g = gid[test_rows]
    test_m = np.array([ntr.get(g, 0) for g in test_g.tolist()])
    test_fold = np.array([fold_of[g] for g in test_g.tolist()])
    ref = check_loss(y[test_rows] - qtrue[test_rows], tau) if qtrue is not None else np.zeros(test_rows.size)

    err = {}                                   # method -> prediction error y - prediction, for every test row
    infos, names = [], None
    for v in range(V):
        fit_groups = [rows_of[g] for g in labels.tolist() if fold_of[g] != v]
        scorers, info = fit_fold(y, X, gid, fit_groups, tau, sizes, np.random.default_rng([int(seed), v, 1]),
                                 static=True, use_eb=use_eb, extras=False, cap=cap)
        info["fold"] = v
        infos.append(info)
        if names is None:
            names = list(scorers)
            err = {nm: np.full(test_rows.size, np.nan) for nm in names}
        _log(f"  fold {v + 1}/{V} fitted, pick={info.get('pick')}", verbose)
        fold_groups = [g for g in labels.tolist() if fold_of[g] == v]
        sizes_v = np.array([ntr[g] for g in fold_groups], dtype=int)
        rows_v = (test_fold == v) & (test_m >= 1)
        ms = [int(m) for m in np.unique(test_m[rows_v])]
        # calibration tuples, shared by all methods: one random (m+1)-subset per held-out group
        cal = {}
        for m in ms:
            cand = [g for g, n in zip(fold_groups, sizes_v) if n >= m + 1]
            if len(cand) >= min_cal:
                rm = np.random.default_rng([int(seed), v, m])
                cal[m] = np.stack([rm.choice(rows_of[g], size=m + 1, replace=False) for g in cand])
        uncal = [m for m in ms if m not in cal]
        pooled = []
        if uncal:
            by_n = {}
            for g, n in zip(fold_groups, sizes_v):
                if n >= max(min(uncal) + 1, 2) and n <= cap + 1:
                    by_n.setdefault(int(n), []).append(rows_of[g])
            pooled = [loo_index(np.stack(lst)) for lst in by_n.values()]
        # test tuples: the support is the whole training set of the group
        tests = {}
        for m in ms:
            ti = np.where(rows_v & (test_m == m))[0]
            ug, inv = np.unique(test_g[ti], return_inverse=True)
            tests[m] = (ti, np.stack([rows_of[g] for g in ug.tolist()]), inv)
        for nm in names:
            s = scorers[nm]
            delta = {m: conformal_offset(s.score(idx[:, :m], idx[:, m]), tau) for m, idx in cal.items()}
            d_pool = conformal_offset(np.concatenate([s.score(S, q) for S, q in pooled]), tau, finite=True) \
                if pooled else 0.0
            for m in ms:
                ti, Sg, inv = tests[m]
                e = s.qres(m)[test_rows[ti]] - s.summ(Sg)[inv]
                err[nm][ti] = e - delta.get(m, d_pool)
    out = dict(methods={}, folds=infos)
    ok = test_m >= 1
    sizes_present = [int(m) for m in np.unique(test_m[ok])]
    w = {m: float(np.mean(test_m[ok] == m)) for m in sizes_present}
    for nm in (names or []):
        e = err[nm]
        valid = ok & np.isfinite(e)
        loss = check_loss(e, tau) - ref
        cov_by = {m: float(np.mean(e[valid & (test_m == m)] <= 0)) for m in sizes_present if (valid & (test_m == m)).any()}
        loss_by = {m: float(np.mean(loss[valid & (test_m == m)])) for m in cov_by}
        out["methods"][nm] = dict(loss=float(np.mean(loss[valid])), cov=float(np.mean(e[valid] <= 0)),
                                  cal_error=float(sum(w[m] * abs(cov_by[m] - tau) for m in cov_by)),
                                  cov_by={int(m): c for m, c in cov_by.items()},
                                  loss_by={int(m): c for m, c in loss_by.items()},
                                  n_test=int(valid.sum()))
    return out
