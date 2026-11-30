#!/usr/bin/env python3
"""Five-minute check of the two libraries before the full run: install, weights, the predict calls, time and GPU
memory on one realistic fit. Run it on the rented machine first.

  python gpu/smoke_test.py --data data/wages.npz            # small: checks that everything works
  python gpu/smoke_test.py --data data/vehicles.npz          # the largest context: time and memory per fit
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", default=["tabicl", "tabpfn"], choices=sorted(MODELS))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    try:
        import torch
        print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(),
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    except ImportError:
        print("torch is not installed", flush=True)
    y, X, gid = load_npz(a.data)
    labels, rows_all = group_rows(gid)
    fold, capped = fold_setup(rows_all, 0, 4, 30)
    G = len(rows_all)
    fit_rows = np.concatenate([capped[j] for j in range(G) if fold[j] != 0])
    test = [j for j in range(G) if fold[j] == 0 and rows_all[j].size >= 2]
    rng = np.random.default_rng(0)
    sup = [r[:1] for r in (rng.permutation(rows_all[j]) for j in test)]
    qry = np.array([rows_all[j][~np.isin(rows_all[j], s)][0] for j, s in zip(test, sup)])
    train = np.concatenate([fit_rows] + sup)
    print(f"{os.path.basename(a.data)}: context {train.size} rows x {X.shape[1]} columns, "
          f"{np.unique(gid[train]).size} categories, {qry.size} queries", flush=True)
    for key in a.models:
        model = MODELS[key](seed=0, device=a.device)
        try:
            import torch
            torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        except ImportError:
            pass
        t0 = time.time()
        model.fit(X[train], y[train], gid[train])
        t1 = time.time()
        Q = model.predict_quantiles(X[qry], gid[qry], LEVELS)
        t2 = time.time()
        cov = [float(np.mean(y[qry] <= Q[:, i])) for i in range(len(LEVELS))]
        cross = float(np.mean((Q[:, 0] > Q[:, 1]) | (Q[:, 1] > Q[:, 2])))
        mem = None
        try:
            import torch
            mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
        except ImportError:
            pass
        print(f"{model.name}: output {Q.shape}, fit {t1 - t0:.1f}s, predict {t2 - t1:.1f}s"
              + (f", peak GPU {mem:.1f} GB" if mem is not None else "")
              + f" | raw coverage at {LEVELS}: " + ", ".join(f"{c:.3f}" for c in cov) + f" | crossing {cross:.3f}",
              flush=True)
    print("Estimate of the full run: 180 fits per model (5 datasets x 3 seeds x 4 folds x 3 repetitions); "
          "multiply the fit + predict time of the largest dataset by 180 for an upper bound.")


if __name__ == "__main__":
    main()
