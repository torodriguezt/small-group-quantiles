#!/usr/bin/env python3
"""Tabular foundation models on the black-box episodes of the paper.

The episodes are drawn exactly as in experiments/run_blackbox.py (same folds, capped rows, supports, queries and
calibration halves for a given seed), so the results are paired with those of GPBoost, LightGBM, the embedding
network and HSS. The model is fitted once per (seed, fold, repetition) on the fitting rows plus all the supports,
and it returns the three levels at once.

Output, in --out (default results/fm): one file per (dataset, level, seed), in the format of run_blackbox.py,
    <name>_tau<tau>_seed<seed>.npz    methods, m, g, fold, rep, RAW, ADJ_SIZE, ADJ_GLOBAL (one column per model)
    <name>_tau<tau>_seed<seed>.json   loss and coverage by support size, fit seconds, peak GPU memory
A (dataset, seed) whose three files exist is skipped, so the script can be relaunched after a crash.

  python gpu/run_fm.py --data data/wages.npz --models tabicl tabpfn
  python gpu/run_fm.py --data data/wages.npz --models dummy --smoke          # laptop check, no GPU
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from fm_models import LEVELS, MODELS  # noqa: E402
from teb.datasets import load_npz  # noqa: E402
from teb.episodes import fold_setup, group_rows  # noqa: E402
from teb.stats import check_loss, split_adjust  # noqa: E402


def stem(out, name, tau, seed):
    return os.path.join(out, f"{name}_tau{tau:g}_seed{seed}")


def peak_gpu_gb():
    try:
        import torch
        if torch.cuda.is_available():
            v = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
            return float(v)
    except ImportError:
        pass
    return None


def run(path, name, seed, cfg):
    y, X, gid = load_npz(path)
    if cfg.get("max_groups"):                              # as the --smoke option of run_blackbox.py
        rng = np.random.default_rng(123)
        labels = np.unique(gid)
        sel = np.isin(gid, rng.choice(labels, min(cfg["max_groups"], labels.size), replace=False))
        y, X, gid = y[sel], X[sel], gid[sel]
    labels, rows_all = group_rows(gid)
    G = len(rows_all)
    V, sizes = cfg["V"], tuple(cfg["sizes"])
    fold, capped = fold_setup(rows_all, seed, V, cfg["cap"])
    rec = dict(m=[], g=[], fold=[], rep=[], half=[])
    raw = {}                                                # model -> list of (n, 3) arrays of y - q_hat
    secs, mem = {}, {}
    for v in range(V):
        fit_rows = np.concatenate([capped[j] for j in range(G) if fold[j] != v])
        test = [j for j in range(G) if fold[j] == v and rows_all[j].size >= 2]
        for rep in range(cfg["reps"]):
            er = np.random.default_rng([int(seed), v, 7919, rep])      # the same stream as run_blackbox.py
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
            for key in cfg["models"]:
                model = MODELS[key](seed=seed, **cfg.get("options", {}).get(key, {}))
                t1 = time.time()
                try:
                    model.fit(X[train], y[train], gid[train])
                    s = y[qry][:, None] - model.predict_quantiles(X[qry], gid[qry], LEVELS)
                except Exception as exc:
                    print(f"[{name}] seed={seed} fold={v} rep={rep} {model.name} FAILED: {type(exc).__name__}: {exc}",
                          flush=True)
                    s = np.full((len(test), len(LEVELS)), np.nan)
                secs.setdefault(model.name, []).append(time.time() - t1)
                g_mem = peak_gpu_gb()
                if g_mem is not None:
                    mem[model.name] = max(mem.get(model.name, 0.0), g_mem)
                raw.setdefault(model.name, []).append(s)
                print(f"[{name}] seed={seed} fold {v + 1}/{V} rep {rep + 1}/{cfg['reps']} {model.name}: "
                      f"{secs[model.name][-1]:.0f}s, context {train.size} rows, {len(test)} queries"
                      + (f", peak GPU {mem[model.name]:.1f} GB" if model.name in mem else ""), flush=True)
            rec["m"].append(m_of)
            rec["g"].append(labels[np.array(test)])
            rec["fold"].append(np.full(len(test), v))
            rec["rep"].append(np.full(len(test), rep))
            rec["half"].append(half)
    names = list(raw)
    m_all, g_all = np.concatenate(rec["m"]), np.concatenate(rec["g"])
    f_all, r_all, h_all = np.concatenate(rec["fold"]), np.concatenate(rec["rep"]), np.concatenate(rec["half"])
    out = {}
    for i, tau in enumerate(LEVELS):
        RAW = np.column_stack([np.concatenate(raw[nm])[:, i] for nm in names])
        ADJ_S, ADJ_G = np.full_like(RAW, np.nan), np.full_like(RAW, np.nan)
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
                       sizes=[int(m) for m in sizes], fit_seconds={k: float(np.mean(x)) for k, x in secs.items()},
                       peak_gpu_gb=mem, by_m={})
        for m in sizes:
            cell = m_all == m
            if not cell.any():
                continue
            d = dict(episodes=int(cell.sum()), groups=int(np.unique(g_all[cell]).size), raw_cov={}, loss_size={},
                     cov_size={}, loss_global={}, cov_global={})
            for k, nm in enumerate(names):
                rs, a_s, a_g = RAW[cell, k], ADJ_S[cell, k], ADJ_G[cell, k]
                ok_r, ok_s, ok_g = np.isfinite(rs), np.isfinite(a_s), np.isfinite(a_g)
                d["raw_cov"][nm] = float(np.mean(rs[ok_r] <= 0)) if ok_r.any() else None
                d["loss_size"][nm] = float(np.mean(check_loss(a_s[ok_s], tau))) if ok_s.any() else None
                d["cov_size"][nm] = float(np.mean(a_s[ok_s] <= 0)) if ok_s.any() else None
                d["loss_global"][nm] = float(np.mean(check_loss(a_g[ok_g], tau))) if ok_g.any() else None
                d["cov_global"][nm] = float(np.mean(a_g[ok_g] <= 0)) if ok_g.any() else None
            summary["by_m"][int(m)] = d
        arrays = dict(methods=np.array(names), m=m_all, g=g_all, fold=f_all, rep=r_all, RAW=RAW, ADJ_SIZE=ADJ_S,
                      ADJ_GLOBAL=ADJ_G)
        out[tau] = (summary, arrays)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, nargs="+", help="one or more data/<name>.npz")
    ap.add_argument("--models", nargs="+", default=["tabicl", "tabpfn"], choices=sorted(MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--V", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--sizes", nargs="+", type=int, default=[1, 2, 3, 5, 10])
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--min-groups", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/fm")
    ap.add_argument("--smoke", action="store_true", help="2 folds, 1 repetition, 2,000 groups, seed 0")
    a = ap.parse_args()
    cfg = dict(V=a.V, reps=a.reps, sizes=a.sizes, cap=a.cap, min_groups=a.min_groups, models=a.models,
               options={k: dict(device=a.device) for k in ("tabicl", "tabpfn")}, max_groups=None)
    seeds = a.seeds
    if a.smoke:
        cfg.update(V=2, reps=1, sizes=[1, 2, 3], max_groups=2000, min_groups=20)
        seeds = [0]
    os.makedirs(a.out, exist_ok=True)
    for path in a.data:
        name = os.path.splitext(os.path.basename(path))[0] + ("_smoke" if a.smoke else "")
        for seed in seeds:
            if all(os.path.exists(stem(a.out, name, t, seed) + ".json") for t in LEVELS):
                print(f"{name} seed={seed}: done before, skipped", flush=True)
                continue
            t0 = time.time()
            for tau, (summary, arrays) in run(path, name, seed, cfg).items():
                summary["seconds"] = time.time() - t0
                base = stem(a.out, name, tau, seed)
                np.savez_compressed(base + ".npz", **arrays)
                with open(base + ".json", "w") as fh:
                    json.dump(summary, fh, indent=1)
            print(f"{name} seed={seed}: written in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
