"""Closed-form rules and ablations on the episodes of the main runs (5 Dec 2026, Tomas: one evaluation scheme).

The second protocol (ten episodes per test group, experiments/run_real.py and its add-ons) leaves the paper. What it
gave there is computed here again on the episodes of the main runs (experiments/pilot_backbone.py: results/bb3_more and
results/ho_bb), on the residuals of the fixed part of GPBoost with trees that the heads run saved (results/bb_heads and
results/ho_heads, <run>_resid.npz, one array per fold), so no model of the covariates is refitted:

  exact rules at the scales of marginal likelihood (the table of coverage before any offset)
    OS_GB      the order statistic r_(ceil(tau m)) of the support residuals
    MODE_GB    b + the exact posterior mode of the working model (asymmetric Laplace errors of scale sigma at level tau,
               a N(0, s2) effect) for the support residuals minus b, with b, sigma and s2 by the marginal likelihood of
               the fitting rows (teb.heads_stat.fit_ald, the fit of the head ALDPRED)
    EB_GB      the same with the exact posterior mean
  ablations of the family, all trained on the same leave-one-out episodes of the fitting folds, drawn again here from a
  stream of their own (rng [seed, fold, 2029]), the family itself trained again on them as the reference:
    FAMR_GB    the family, three parameters (teb.family_one.train_one, path "p"), the reference of the ablations
    FAMPC_GB   a prior center as a fourth parameter (path "pc")
    FAMSZ_GB   one member of the family per support size (teb.heads_cov.train_by_size)
    FAMPT_GB   the shape fixed at the level, p = tau, with the two scales trained (tempered empirical Bayes trained by
               the pinball loss), and the linear branch as in train_one
  and, per episode, the mean of the support residuals (SUPMEAN), for the coverage by third of it.
With --linear, instead, the linear backbone of the main runs (the fixed part of the Gaussian mixed model, whose
residuals carry BLUP, LSEB and NPMLE there), fitted again on each fold (teb.baselines.lmm_fit, deterministic; BLUP
comes out again as a control, to be checked against the main run):
    LINFIX     the backbone alone (the tau-quantile of its residuals on the fitting rows as a constant)
    MEAN_LIN   the shrunken mean trained by the pinball loss (teb.family_one.train_linear)
    FAM1_LIN   the family (train_one, path "p"), both on leave-one-out episodes from rng [seed, fold, 2031]
With --stat, instead, the statistical heads of the main runs (teb.heads_stat, fitted by likelihood) on the same
residuals of the heads run, so that every head on the fixed part of GPBoost comes from one fit of it (GPBoost with four
threads is not deterministic: two fits of the same configuration differ; 5 Dec 2026):
    ALDPRED_GB, LSEB_GB, NPMLE_GB    as ALDPRED_<b>, LSEB_<b>, NPMLE_<b> of experiments/pilot_backbone.py --stat, the
               NPMLE drawing from rng [seed, fold, 2039]

With --modes (6 Dec 2026, Tomas: the family of modes trained with (3), and the 2x2 of statistic by training), the
posterior mode against the posterior mean, each with its scales chosen by marginal likelihood or trained by the
criterion (3) of v0.8 (eq:train), on the residuals and the episodes of the ablations (rng [seed, fold, 2029]):
    MODE_GB, EB_GB    the exact rules at the scales of marginal likelihood (as above)
    MODEFAM_GB        the family of modes (teb.family_mode, shape p and scale c = s kappa) trained by (3)
    MODEFAMPT_GB      the same with the shape fixed at p = tau (the mode of the working model, its scale trained)
    FAMR_GB, FAMPT_GB the family of means trained by (3), shape free and at p = tau (as above: must equal those of
                      results/main_closed, a check of v0.8/scripts/modes_2x2.py)
Output in its own folder (default results/main_modes).

The episodes are rebuilt from the seed with the streams of pilot_backbone.py (fold_setup, then rng [seed, fold, 7919,
rep] for the sizes, the supports, the queries and the halves) and every (m, g, fold, rep) is checked against the npz of
the heads run, so the rows of the output are those of that npz, in its order. Calibration as there: one offset per
(fold, repetition, size) with halves of groups, when the block has at least --min-groups groups.

  python experiments/main_closed.py --heads results/bb_heads --data data/wages.npz data/airbnb.npz ... --workers 7
  python experiments/main_closed.py --heads results/ho_heads --data data/imdb.npz --heldout --workers 7
  python experiments/main_closed.py --modes --heads results/bb_heads --data data/wages.npz ... --workers 7

Output, in --out (default results/main_closed): <name>_tau<tau>_seed<seed>.{json,npz} in the format of run_blackbox.py
(methods, m, g, fold, rep, RAW, ADJ_SIZE, ADJ_GLOBAL) plus SUPMEAN and half. A pair that exists is skipped.
The settings (V, repetitions, sizes, cap) are read from the json of the heads run.

Status: written on 5 Dec 2026; tests/test_main_closed.py (synthetic data).
"""
import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import numpy as np  # noqa: E402
from scipy.optimize import minimize, minimize_scalar  # noqa: E402

from teb import family_one as F1  # noqa: E402
from teb.datasets import load_npz  # noqa: E402
from teb.episodes import episode_index, fold_setup, forecast_time, group_rows, in_time_order  # noqa: E402
from teb.family import GRID_LG, PARSIMONY, loo_loss, post_mean, post_mode, rule_linear  # noqa: E402
from teb.stats import check_loss, split_adjust  # noqa: E402

METHODS = ("OS_GB", "MODE_GB", "EB_GB", "FAMR_GB", "FAMPC_GB", "FAMSZ_GB", "FAMPT_GB")
METHODS_LIN = ("BLUP", "LINFIX", "MEAN_LIN", "FAM1_LIN")      # BLUP: a control, equal to that of the main run
METHODS_STAT = ("ALDPRED_GB", "LSEB_GB", "NPMLE_GB")
METHODS_MODES = ("MODE_GB", "EB_GB", "MODEFAM_GB", "MODEFAMPT_GB", "FAMR_GB", "FAMPT_GB")


def rebuild(rows_all, seed, V, cap, sizes, reps, t_fc):
    """Fold of each group, and per fold: the fitting groups (capped rows) and, per repetition, the episodes of the
    test groups (sizes, supports, queries, halves), with the streams of experiments/pilot_backbone.py."""
    G = len(rows_all)
    fold, capped = fold_setup(rows_all, seed, V, cap)
    out = []
    for v in range(V):
        fit_groups = [capped[j] for j in range(G) if fold[j] != v]
        test = [j for j in range(G) if fold[j] == v and rows_all[j].size >= 2]
        blocks = []
        for rep in range(reps):
            er = np.random.default_rng([int(seed), v, 7919, rep])
            m_of, sup, qry = [], [], []
            for j in test:
                feas = [m for m in sizes if rows_all[j].size >= m + 1]
                m = int(er.choice(feas))
                pick = in_time_order(er.choice(rows_all[j], m + 1, replace=False), t_fc)
                m_of.append(m)
                sup.append(pick[:m])
                qry.append(int(pick[m]))
            half = er.permutation(len(test)) % 2
            blocks.append((np.array(m_of), sup, np.array(qry), half))
        out.append((fit_groups, test, blocks))
    return fold, out


def train_fixed_shape(ep, tau, scale, max_ep=6000, rng=None, n_starts=4, maxiter=240):
    """The family with its shape fixed at p = tau: train_one of teb.family_one with the grid and the search over the two
    scales only, and the same choice between the posterior and the linear branch."""
    rng = np.random.default_rng(0) if rng is None else rng
    scale = float(scale) if scale > 0 else 1.0
    data = {}
    for m in sorted(ep):
        S, q = np.asarray(ep[m][0], float), np.asarray(ep[m][1], float)
        if q.size > max_ep:
            sel = rng.choice(q.size, max_ep, replace=False)
            S, q = S[sel], q[sel]
        if q.size:
            data[int(m)] = (S, q)
    w = {m: 1.0 / len(data) for m in data}

    def crit(rule_of_m):
        parts = {m: loo_loss(q - rule_of_m(m, S), tau) for m, (S, q) in data.items()}
        return float(sum(w[m] * parts[m][0] for m in parts)), parts

    def obj(th):
        if not F1._in_box("p", (tau, th[0], th[1])):
            return 1e9
        val, _ = crit(lambda m, S: F1.rule_shape(S, tau, th[0], th[1], scale))
        return val if np.isfinite(val) else 1e9

    grid = sorted((obj((a, k)), (a, k)) for a in F1.GRID_LS1 for k in F1.GRID_LK1)
    best = (grid[0][0], np.array(grid[0][1], float))
    for _, st in grid[:n_starts]:
        res = minimize(obj, np.array(st, float), method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1e-9, maxiter=maxiter))
        if res.fun < best[0]:
            best = (float(res.fun), np.array(res.x, float))
    vals = np.array([crit(lambda m, S, g=g: rule_linear(S, g))[0] for g in GRID_LG])
    j = int(np.argmin(vals))
    lin_val, lin_lg = float(vals[j]), float(GRID_LG[j])
    lo, hi = float(GRID_LG[max(j - 1, 0)]), float(GRID_LG[min(j + 1, GRID_LG.size - 1)])
    if hi > lo:
        res = minimize_scalar(lambda g: crit(lambda m, S: rule_linear(S, g))[0], bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-3))
        if res.fun < lin_val:
            lin_val, lin_lg = float(res.fun), float(res.x)
    n_ep = {m: int(q.size) for m, (S, q) in data.items()}
    if lin_val <= best[0] * (1.0 + PARSIMONY):
        val, parts = crit(lambda m, S: rule_linear(S, lin_lg))
        return F1.OneRule(float(tau), scale, "linear", "p", (lin_lg,), {m: p[1] for m, p in parts.items()},
                          {m: p[0] for m, p in parts.items()}, val, best[0], lin_val, w, n_ep)
    th = (float(tau), float(best[1][0]), float(best[1][1]))
    val, parts = crit(lambda m, S: F1.rule_shape(S, tau, th[1], th[2], scale))
    return F1.OneRule(float(tau), scale, "posterior", "p", th, {m: p[1] for m, p in parts.items()},
                      {m: p[0] for m, p in parts.items()}, val, best[0], lin_val, w, n_ep)


def fold_rules(rt, gid, fit_groups, tau, sizes, cap, rng, t_fc, ablations=True):
    """The summaries of METHODS on the residuals rt of one fold (functions of the (B, m) matrix of support rows), and
    their descriptions."""
    from teb.heads_cov import train_by_size
    from teb.heads_stat import fit_ald
    groups = [np.asarray(r) for r in fit_groups if len(r) > 0]
    fit_rows = np.concatenate(groups)
    t0 = time.time()
    ald = fit_ald(rt, gid, fit_rows, tau)
    b, sig, s2 = ald.intercept, ald.sigma, ald.s2

    def os_summ(S):
        m = S.shape[1]
        k = min(max(int(np.ceil(tau * m)), 1), m)
        return np.sort(rt[S], axis=1)[:, k - 1]

    summ = {"OS_GB": os_summ,
            "MODE_GB": lambda S: b + post_mode(rt[S] - b, tau, sig, s2),
            "EB_GB": lambda S: b + post_mean(rt[S] - b, tau, sig, s2)}
    desc = dict(ald=ald.describe(), ald_seconds=time.time() - t0)
    if ablations:
        t1 = time.time()
        ep = episode_index([r for r in groups if r.size >= 2], rng, small_m=tuple(sizes), loo_other=False, cap=cap,
                           max_per_m=3000, time=t_fc)
        ept = {m: (rt[S], rt[q]) for m, (S, q) in ep.items()}
        scale = float(np.std(rt[fit_rows])) or 1.0
        rules = {"FAMR_GB": F1.train_one(ept, tau, scale, path="p", rng=rng),
                 "FAMPC_GB": F1.train_one(ept, tau, scale, path="pc", rng=rng),
                 "FAMSZ_GB": train_by_size(ept, tau, scale, path="p", rng=rng),
                 "FAMPT_GB": train_fixed_shape(ept, tau, scale, rng=rng)}
        for nm, r in rules.items():
            summ[nm] = lambda S, r=r: r.predict(rt[S])
        desc.update({nm.lower(): r.describe() for nm, r in rules.items()}, scale=scale,
                    episodes={int(m): int(q.size) for m, (S, q) in ep.items()}, ablation_seconds=time.time() - t1)
    return summ, desc


def mode_rules(rt, gid, fit_groups, tau, sizes, cap, rng, t_fc):
    """The rules of --modes on the residuals rt of one fold: the 2x2 of statistic (mode, mean) by training (marginal
    likelihood, criterion (3)), on the episodes of fold_rules (the same stream, drawn first)."""
    from teb.family_mode import train_mode
    from teb.heads_stat import fit_ald
    groups = [np.asarray(r) for r in fit_groups if len(r) > 0]
    fit_rows = np.concatenate(groups)
    t0 = time.time()
    ald = fit_ald(rt, gid, fit_rows, tau)
    b, sig, s2 = ald.intercept, ald.sigma, ald.s2
    summ = {"MODE_GB": lambda S: b + post_mode(rt[S] - b, tau, sig, s2),
            "EB_GB": lambda S: b + post_mean(rt[S] - b, tau, sig, s2)}
    desc = dict(ald=ald.describe(), ald_seconds=time.time() - t0)
    t1 = time.time()
    ep = episode_index([r for r in groups if r.size >= 2], rng, small_m=tuple(sizes), loo_other=False, cap=cap,
                       max_per_m=3000, time=t_fc)
    ept = {m: (rt[S], rt[q]) for m, (S, q) in ep.items()}
    scale = float(np.std(rt[fit_rows])) or 1.0
    rules = {"FAMR_GB": F1.train_one(ept, tau, scale, path="p", rng=rng),
             "FAMPT_GB": train_fixed_shape(ept, tau, scale, rng=rng),
             "MODEFAM_GB": train_mode(ept, tau, scale, path="p", rng=rng),
             "MODEFAMPT_GB": train_mode(ept, tau, scale, path="tau", rng=rng)}
    for nm, r in rules.items():
        summ[nm] = lambda S, r=r: r.predict(rt[S])
    desc.update({nm.lower(): r.describe() for nm, r in rules.items()}, scale=scale,
                episodes={int(m): int(q.size) for m, (S, q) in ep.items()}, rules_seconds=time.time() - t1)
    return summ, desc


def linear_rules(y, X, gid, fit_groups, tau, sizes, cap, rng, t_fc):
    """The heads of --linear on the residuals of the fixed part of the Gaussian mixed model of one fold."""
    from teb.baselines import lmm_fit
    groups = [np.asarray(r) for r in fit_groups if len(r) > 0]
    fit_rows = np.concatenate(groups)
    t0 = time.time()
    lf = lmm_fit(y, X, gid, fit_rows)
    rl, gam = y - X @ lf["beta"], float(lf["gamma"])
    ep = episode_index([r for r in groups if r.size >= 2], rng, small_m=tuple(sizes), loo_other=False, cap=cap,
                       max_per_m=3000, time=t_fc)
    ept = {m: (rl[S], rl[q]) for m, (S, q) in ep.items()}
    scale = float(np.std(rl[fit_rows])) or 1.0
    fam = F1.train_one(ept, tau, scale, path="p", rng=rng)
    lin = F1.train_linear(ept, tau, rng=rng)
    off = float(np.quantile(rl[fit_rows], tau))
    summ = {"BLUP": lambda S: S.shape[1] * gam / (1.0 + S.shape[1] * gam) * rl[S].mean(axis=1),
            "LINFIX": lambda S: np.full(S.shape[0], off), "MEAN_LIN": lambda S: lin.predict(rl[S]),
            "FAM1_LIN": lambda S: fam.predict(rl[S])}
    return rl, summ, dict(fam1_lin=fam.describe(), mean_lin=lin.describe(), scale=scale, seconds=time.time() - t0)


def stat_rules(rt, gid, fit_groups, tau, rng):
    """The heads of --stat on the residuals rt of one fold, as in experiments/pilot_backbone.py (stat_scorers)."""
    from teb.heads_stat import fit_heads
    fit_rows = np.concatenate([np.asarray(r) for r in fit_groups if len(r) > 0])
    summ, desc = {}, {}
    for nm, (f, d) in fit_heads(rt, gid, fit_rows, tau, rng=rng, which=("ALDPRED", "LSEB", "NPMLE"), safe=True).items():
        if f is None:
            raise RuntimeError(f"statistical head {nm} failed: {d['error']}")
        summ[f"{nm}_GB"] = f
        desc[nm.lower()] = d
    return summ, desc


def run(data_path, heads_dir, name, tau, seed, min_groups=40, ablations=True, linear=False, stat=False, modes=False):
    t0 = time.time()
    base = os.path.join(heads_dir, f"{name}_tau{tau:g}_seed{seed}")
    js = json.load(open(base + ".json"))
    ref = np.load(base + ".npz", allow_pickle=False)
    res = None if linear else np.load(base + "_resid.npz", allow_pickle=False)
    V, reps, sizes = int(js["V"]), int(js["reps"]), tuple(int(m) for m in js["sizes"])
    cap = 30
    y, X, gid = load_npz(data_path)
    labels, rows_all = group_rows(gid)
    t_fc = forecast_time(X)
    _, folds = rebuild(rows_all, seed, V, cap, sizes, reps, t_fc)
    if linear:
        raw = {nm: [] for nm in METHODS_LIN}
    elif stat:
        raw = {nm: [] for nm in METHODS_STAT}
    elif modes:
        raw = {nm: [] for nm in METHODS_MODES}
    else:
        raw = {nm: [] for nm in METHODS if ablations or not nm.startswith("FAM")}
    rec = dict(m=[], g=[], fold=[], rep=[], half=[], supmean=[])
    descs = []
    for v, (fit_groups, test, blocks) in enumerate(folds):
        if linear:
            rt, summ, desc = linear_rules(y, X, gid, fit_groups, tau, sizes, cap,
                                          np.random.default_rng([int(seed), v, 2031]), t_fc)
        elif stat:
            rt = np.asarray(res[f"GB_fold{v}"], float)
            summ, desc = stat_rules(rt, gid, fit_groups, tau, np.random.default_rng([int(seed), v, 2039]))
        elif modes:
            rt = np.asarray(res[f"GB_fold{v}"], float)
            summ, desc = mode_rules(rt, gid, fit_groups, tau, sizes, cap, np.random.default_rng([int(seed), v, 2029]),
                                    t_fc)
        else:
            rt = np.asarray(res[f"GB_fold{v}"], float)
            summ, desc = fold_rules(rt, gid, fit_groups, tau, sizes, cap, np.random.default_rng([int(seed), v, 2029]),
                                    t_fc, ablations=ablations)
        descs.append(dict(fold=v, **desc))
        for rep, (m_of, sup, qry, half) in enumerate(blocks):
            for nm in raw:
                s = np.full(len(test), np.nan)
                for m in np.unique(m_of):
                    sel = np.where(m_of == m)[0]
                    S = np.stack([sup[i] for i in sel])
                    s[sel] = rt[qry[sel]] - summ[nm](S)
                raw[nm].append(s)
            rec["m"].append(m_of)
            rec["g"].append(labels[np.array(test)])
            rec["fold"].append(np.full(len(test), v))
            rec["rep"].append(np.full(len(test), rep))
            rec["half"].append(half)
            rec["supmean"].append(np.array([rt[s].mean() for s in sup]))
        print(f"[{name}] tau={tau} seed={seed} fold {v + 1}/{V} ({time.time() - t0:.0f}s)", flush=True)
    arr = {k: np.concatenate(v) for k, v in rec.items()}
    for k in ("m", "g", "fold", "rep"):                       # the episodes of the main run, row by row
        if not np.array_equal(arr[k], ref[k]):
            raise RuntimeError(f"{name} tau={tau} seed={seed}: the rebuilt episodes differ from {base}.npz in {k}")
    names = list(raw)
    RAW = np.column_stack([np.concatenate(raw[nm]) for nm in names])
    ADJ_S, ADJ_G = np.full_like(RAW, np.nan), np.full_like(RAW, np.nan)
    m_all, f_all, r_all, h_all = arr["m"], arr["fold"], arr["rep"], arr["half"]
    for v in range(V):
        for rep in range(reps):
            blk = (f_all == v) & (r_all == rep)
            for k in range(len(names)):
                ADJ_G[blk, k] = split_adjust(RAW[blk, k], h_all[blk], tau)
            for m in sizes:
                cell = blk & (m_all == m)
                if cell.sum() < min_groups:
                    continue
                for k in range(len(names)):
                    ADJ_S[cell, k] = split_adjust(RAW[cell, k], h_all[cell], tau)
    summary = dict(name=name, tau=float(tau), seed=int(seed), V=V, reps=reps, sizes=list(sizes), methods=names,
                   heads_run=base, folds=descs, by_m={}, seconds=float(time.time() - t0))
    for m in sizes:
        cell = m_all == m
        if not cell.any():
            continue
        d = dict(episodes=int(cell.sum()), groups=int(np.unique(arr["g"][cell]).size), raw_cov={}, loss_size={},
                 cov_size={})
        for k, nm in enumerate(names):
            a_s = ADJ_S[cell, k]
            ok = np.isfinite(a_s)
            d["raw_cov"][nm] = float(np.mean(RAW[cell, k] <= 0))
            d["loss_size"][nm] = float(np.mean(check_loss(a_s[ok], tau))) if ok.any() else None
            d["cov_size"][nm] = float(np.mean(a_s[ok] <= 0)) if ok.any() else None
        summary["by_m"][int(m)] = d
    arrays = dict(methods=np.array(names), m=m_all, g=arr["g"], fold=f_all, rep=r_all, half=h_all, RAW=RAW,
                  ADJ_SIZE=ADJ_S, ADJ_GLOBAL=ADJ_G, SUPMEAN=arr["supmean"])
    return summary, arrays


def one(task):
    data_path, heads_dir, name, tau, seed, out, ablations, linear = task[:8]
    stat = task[8] if len(task) > 8 else False
    modes = task[9] if len(task) > 9 else False
    stem = os.path.join(out, f"{name}_tau{tau:g}_seed{seed}")
    try:
        summary, arrays = run(data_path, heads_dir, name, tau, seed, ablations=ablations, linear=linear, stat=stat,
                              modes=modes)
        np.savez_compressed(stem + ".npz", **arrays)
        with open(stem + ".json", "w") as fh:
            json.dump(summary, fh, indent=1, default=float)
        return f"{name} tau={tau} seed={seed}: done in {summary['seconds']:.0f}s"
    except Exception as exc:
        import traceback
        with open(stem + ".error.txt", "w") as fh:
            fh.write(traceback.format_exc())
        return f"{name} tau={tau} seed={seed}: FAILED ({type(exc).__name__}: {exc})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--heads", required=True, help="the heads run: <name>_tau<tau>_seed<seed>.{json,npz} and _resid.npz")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.05, 0.5, 0.95])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--no-ablations", action="store_true", help="the exact rules only")
    ap.add_argument("--linear", action="store_true", help="the heads on the linear backbone instead (METHODS_LIN)")
    ap.add_argument("--stat", action="store_true", help="the statistical heads instead (METHODS_STAT); use another --out")
    ap.add_argument("--modes", action="store_true",
                    help="the mode against the mean, by marginal likelihood and by (3) (METHODS_MODES); default --out "
                         "results/main_modes")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="default results/main_closed (results/main_modes with --modes)")
    ap.add_argument("--heldout", action="store_true", help="allow the held-out datasets (docs/HELDOUT.md)")
    a = ap.parse_args(argv)
    if sum((a.linear, a.stat, a.modes)) > 1:
        raise SystemExit("--linear, --stat and --modes are separate runs: give one")
    if a.out is None:
        a.out = "results/main_modes" if a.modes else "results/main_closed"
    os.makedirs(a.out, exist_ok=True)
    tasks = []
    for path in a.data:
        name = os.path.splitext(os.path.basename(path))[0]
        if name in ("imdb", "news", "spotify") and not a.heldout:
            raise SystemExit(f"{name}: held-out dataset (docs/HELDOUT.md); pass --heldout to run it")
        tasks += [(path, a.heads, name, t, s, a.out, not a.no_ablations, a.linear, a.stat, a.modes) for s in a.seeds
                  for t in a.taus
                  if not os.path.exists(os.path.join(a.out, f"{name}_tau{t:g}_seed{s}.json"))]
    print(f"{len(tasks)} runs to do, {a.workers} workers", flush=True)
    msgs = []
    if a.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            msgs.append(one(t))
            print(msgs[-1], flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.workers, len(tasks))) as pool:
            for msg in pool.imap_unordered(one, tasks, chunksize=1):
                msgs.append(msg)
                print(msg, flush=True)
    return 1 if any("FAILED" in m for m in msgs) else 0


if __name__ == "__main__":
    sys.exit(main())
