"""m-shot benchmark of the black-box competitors (GPBoost, LightGBM, CatBoost, embedding networks).

A black box cannot condition on a group's rows in closed form. For each fold and repetition, every test group is
given ONE support size m (uniformly among the sizes it can afford), a random support of m rows and one query row;
each model is refitted on the rows of the fit folds plus all supports, and predicts the queries. The closed-form
methods (pooled, BLUP, 2STEP, TEB, FAM) are evaluated on exactly the same episodes, so the comparison is paired.

Three versions of every method are reported:
    raw      the prediction as it comes out of the model (its coverage by m shows the miscalibration)
    global   plus one conformal offset common to all sizes (split in two halves of groups)
    size     plus one conformal offset per support size (the treatment every method gets in run_real.py)

Folds and capped rows are those of run_real.py for the same seed. Output per (level, seed), in --out:
    <name>_tau<tau>_seed<seed>.json   summary per support size and method, chosen settings, fit times
    <name>_tau<tau>_seed<seed>.npz    one row per episode: m, group, fold, repetition, raw and adjusted scores

Examples
  python experiments/run_blackbox.py --data data/vehicles.npz --workers 9
  python experiments/run_blackbox.py --data data/wages.npz --models gpboost lightgbm --tune
  python experiments/run_blackbox.py --data data/rossmann.npz --smoke

Status: NOT executed. See the notes at the top of teb/blackbox.py about the library calls.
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

from teb import blackbox as bb  # noqa: E402
from teb.datasets import load_npz  # noqa: E402
from teb.episodes import fold_setup, group_rows  # noqa: E402
from teb.pipeline import fit_fold  # noqa: E402
from teb.stats import check_loss, split_adjust  # noqa: E402

CLOSED = ("pooled", "BLUP", "2STEP", "TEB", "FAM")


def makers(tau, threads, seed):
    return {
        "LightGBM": lambda **kw: bb.LightGBMQuantile(tau, threads=threads, seed=seed, **kw),
        "CatBoost": lambda **kw: bb.CatBoostQuantile(tau, threads=threads, seed=seed, **kw),
        "GPBtree-FL": lambda **kw: bb.GPBoostTrees(tau, "fl", threads, **kw),
        "Emb-add": lambda **kw: bb.EmbeddingNet(tau, additive=True, seed=seed, threads=threads, **kw),
        "Emb-MLP": lambda **kw: bb.EmbeddingNet(tau, additive=False, seed=seed, threads=threads, **kw),
    }


def stem(out, name, tau, seed):
    return os.path.join(out, f"{name}_tau{tau:g}_seed{seed}")


def run(path, name, tau, seed, cfg):
    t0 = time.time()
    y, X, gid = load_npz(path)
    if cfg.get("max_groups"):
        rng = np.random.default_rng(123)
        labels = np.unique(gid)
        sel = np.isin(gid, rng.choice(labels, min(cfg["max_groups"], labels.size), replace=False))
        y, X, gid = y[sel], X[sel], gid[sel]
    labels, rows_all = group_rows(gid)
    G = len(rows_all)
    V, sizes = cfg["V"], tuple(cfg["sizes"])
    fold, capped = fold_setup(rows_all, seed, V, cfg["cap"])
    rec = dict(m=[], g=[], fold=[], rep=[], half=[])
    raw, fit_secs, tuned, tune_log, infos = {}, {}, {}, {}, []
    for v in range(V):
        fit_groups = [capped[j] for j in range(G) if fold[j] != v]
        fit_rows = np.concatenate(fit_groups)
        scorers, info = fit_fold(y, X, gid, fit_groups, tau, sizes, np.random.default_rng([int(seed), v, 1]),
                                 static=False, use_eb=cfg["use_eb"], extras=False, cap=cfg["cap"])
        info["fold"] = v
        infos.append(info)                       # fitted parameters of the closed-form methods, as in run_real.py
        if cfg["tune"] and v == 0:
            have = bb.available()
            need = dict(LightGBM="lightgbm", CatBoost="catboost")
            need["GPBtree-FL"] = "gpboost"
            need.update({"Emb-add": "torch", "Emb-MLP": "torch"})
            want = dict(LightGBM="lightgbm", CatBoost="catboost")
            want["GPBtree-FL"] = "gpboost_trees"
            want.update({"Emb-add": "nn", "Emb-MLP": "nn"})
            for nm, make in makers(tau, cfg["threads"], seed).items():
                if want[nm] in cfg["models"] and have[need[nm]]:
                    best, log = bb.tune(make, bb.TUNE_GRID[nm], X, y, gid, fit_groups, tau,
                                        np.random.default_rng([int(seed), 4242]))
                    tuned[nm], tune_log[nm] = best, [[float(l), kw] for l, kw in log]
                    print(f"[{name}] tau={tau} seed={seed} tuned {nm}: {best}", flush=True)
        test = [j for j in range(G) if fold[j] == v and rows_all[j].size >= 2]
        for rep in range(cfg["reps"]):
            er = np.random.default_rng([int(seed), v, 7919, rep])
            m_of, sup, qry = [], [], []
            for j in test:
                feas = [m for m in sizes if rows_all[j].size >= m + 1]
                m = int(er.choice(feas))
                pick = er.choice(rows_all[j], m + 1, replace=False)
                m_of.append(m)
                sup.append(pick[:m])
                qry.append(int(pick[m]))
            m_of, qry = np.array(m_of), np.array(qry)
            half = er.permutation(len(test)) % 2
            train = np.concatenate([fit_rows] + sup)
            for model in bb.default_models(tau, cfg["models"], cfg["threads"], seed, tuned):
                t1 = time.time()
                try:
                    model.fit(X[train], y[train], gid[train])
                    s = y[qry] - model.predict(X[qry], gid[qry])
                except Exception as exc:
                    print(f"[{name}] tau={tau} seed={seed} fold={v} rep={rep} {model.name} FAILED: "
                          f"{type(exc).__name__}: {exc}", flush=True)
                    s = np.full(len(test), np.nan)
                raw.setdefault(model.name, []).append(np.asarray(s, float))
                fit_secs.setdefault(model.name, []).append(time.time() - t1)
            for nm in CLOSED:
                if nm not in scorers:
                    continue
                s = np.full(len(test), np.nan)
                for m in np.unique(m_of):
                    sel = np.where(m_of == m)[0]
                    s[sel] = scorers[nm].score(np.stack([sup[i] for i in sel]), qry[sel])
                raw.setdefault(nm, []).append(s)
            rec["m"].append(m_of)
            rec["g"].append(labels[np.array(test)])
            rec["fold"].append(np.full(len(test), v))
            rec["rep"].append(np.full(len(test), rep))
            rec["half"].append(half)
            print(f"[{name}] tau={tau} seed={seed} fold {v + 1}/{V} rep {rep + 1}/{cfg['reps']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    names = list(raw)
    m_all, g_all = np.concatenate(rec["m"]), np.concatenate(rec["g"])
    f_all, r_all, h_all = np.concatenate(rec["fold"]), np.concatenate(rec["rep"]), np.concatenate(rec["half"])
    RAW = np.column_stack([np.concatenate(raw[nm]) for nm in names])
    ADJ_S = np.full_like(RAW, np.nan)
    ADJ_G = np.full_like(RAW, np.nan)
    for v in range(V):
        for rep in range(cfg["reps"]):
            blk = (f_all == v) & (r_all == rep)
            for k in range(len(names)):
                s = RAW[blk, k]
                if s.size and np.all(np.isfinite(s)):
                    ADJ_G[blk, k] = split_adjust(s, h_all[blk], tau)
            for m in sizes:
                cell = blk & (m_all == m)
                if cell.sum() < cfg["min_groups"]:
                    continue
                for k in range(len(names)):
                    s = RAW[cell, k]
                    if np.all(np.isfinite(s)):
                        ADJ_S[cell, k] = split_adjust(s, h_all[cell], tau)
    summary = dict(name=name, tau=float(tau), seed=int(seed), V=int(V), reps=int(cfg["reps"]), methods=names,
                   sizes=[int(m) for m in sizes], tuned=tuned, tune_log=tune_log,
                   fit_seconds={k: float(np.mean(v)) for k, v in fit_secs.items()}, folds=infos, by_m={},
                   seconds=float(time.time() - t0))
    for m in sizes:
        cell = m_all == m
        if not cell.any():
            continue
        d = dict(episodes=int(cell.sum()), groups=int(np.unique(g_all[cell]).size), raw_cov={}, loss_size={},
                 cov_size={}, loss_global={}, cov_global={})
        for k, nm in enumerate(names):
            rs, a_s, a_g = RAW[cell, k], ADJ_S[cell, k], ADJ_G[cell, k]
            ok_s, ok_g = np.isfinite(a_s), np.isfinite(a_g)
            d["raw_cov"][nm] = float(np.mean(rs[np.isfinite(rs)] <= 0)) if np.isfinite(rs).any() else None
            d["loss_size"][nm] = float(np.mean(check_loss(a_s[ok_s], tau))) if ok_s.any() else None
            d["cov_size"][nm] = float(np.mean(a_s[ok_s] <= 0)) if ok_s.any() else None
            d["loss_global"][nm] = float(np.mean(check_loss(a_g[ok_g], tau))) if ok_g.any() else None
            d["cov_global"][nm] = float(np.mean(a_g[ok_g] <= 0)) if ok_g.any() else None
        summary["by_m"][int(m)] = d
    arrays = dict(methods=np.array(names), m=m_all, g=g_all, fold=f_all, rep=r_all, RAW=RAW, ADJ_SIZE=ADJ_S,
                  ADJ_GLOBAL=ADJ_G)
    return summary, arrays


def one(task):
    path, name, tau, seed, cfg, out = task
    try:
        summary, arrays = run(path, name, tau, seed, cfg)
        base = stem(out, name, tau, seed)
        np.savez_compressed(base + ".npz", **arrays)
        with open(base + ".json", "w") as fh:
            json.dump(summary, fh, indent=1, default=float)
        return f"{name} tau={tau} seed={seed}: done in {summary['seconds']:.0f}s"
    except Exception as exc:
        import traceback
        with open(stem(out, name, tau, seed) + ".error.txt", "w") as fh:
            fh.write(traceback.format_exc())
        return f"{name} tau={tau} seed={seed}: FAILED ({type(exc).__name__}: {exc})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.05, 0.5, 0.95])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--V", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3, help="repetitions per fold (each one refits every model)")
    ap.add_argument("--sizes", nargs="+", type=int, default=[1, 2, 3, 5, 10])
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--min-groups", type=int, default=40)
    ap.add_argument("--models", nargs="+", default=["gpboost", "lightgbm", "catboost", "nn"],
                    choices=["gpboost", "gpboost_trees", "lightgbm", "catboost", "nn"])
    ap.add_argument("--tune", action="store_true", help="choose the settings of the trees and networks on an inner task")
    ap.add_argument("--no-eb", action="store_true", help="skip the exact EB fit for the paired closed-form methods")
    ap.add_argument("--threads", type=int, default=1, help="threads of each model")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results/blackbox")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    name = a.name or os.path.splitext(os.path.basename(a.data))[0]
    cfg = dict(V=a.V, reps=a.reps, sizes=a.sizes, cap=a.cap, min_groups=a.min_groups, models=tuple(a.models),
               tune=a.tune, use_eb=not a.no_eb, threads=a.threads, max_groups=None)
    taus, seeds = a.taus, a.seeds
    if a.smoke:
        cfg.update(V=2, reps=1, sizes=[1, 2, 3], max_groups=2000, min_groups=20, tune=False)
        taus, seeds, name = [0.9], [0], name + "_smoke"
    print("libraries installed:", bb.available(), flush=True)
    os.makedirs(a.out, exist_ok=True)
    tasks = [(a.data, name, t, s, cfg, a.out) for s in seeds for t in taus
             if not os.path.exists(stem(a.out, name, t, s) + ".json")]
    print(f"{name}: {len(tasks)} runs to do, {a.workers} workers", flush=True)
    if a.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            print(one(t), flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.workers, len(tasks))) as pool:       # spawn: safe with torch / OpenMP
            for msg in pool.imap_unordered(one, tasks, chunksize=1):
                print(msg, flush=True)


if __name__ == "__main__":
    main()
