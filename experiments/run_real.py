"""m-shot benchmark on a real dataset: all closed-form methods, several levels and several fold assignments.

For each (level, seed) the script writes two files in --out:
    <name>_tau<tau>_seed<seed>.json   settings, fitted parameters of every fold and, per support size m: loss,
                                      coverage after the size offset, coverage of the raw prediction and
                                      coverage by tercile of the support mean, for every method
    <name>_tau<tau>_seed<seed>.npz    group-level losses and coverages (used for the bootstrap over groups)
A run whose JSON already exists is skipped, so the script can be relaunched after an interruption.

Examples
  python experiments/run_real.py --data data/vehicles.npz --workers 9
  python experiments/run_real.py --data data/wages.npz --taus 0.95 --seeds 0 --reps 5
  python experiments/run_real.py --data data/rossmann.npz --smoke                  (a few minutes)

Time: with the exact EB fit, one (level, seed) of the vehicles data (176k rows, 128 covariates, V = 4) took about
ten minutes on a laptop core; the other datasets tried took one to four minutes.

Status: not executed in this form; it wraps teb.mshot.run_mshot, which follows the script run on 29 Nov 2026
(prototypes/codigo/real_final.py).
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

from teb.datasets import load_npz  # noqa: E402
from teb.mshot import run_mshot  # noqa: E402


def stem(out, name, tau, seed):
    return os.path.join(out, f"{name}_tau{tau:g}_seed{seed}")


def one(task):
    path, name, tau, seed, cfg, out = task
    t0 = time.time()
    try:
        y, X, gid = load_npz(path)
        if cfg.get("max_groups"):                              # smoke runs: a random subset of the groups
            rng = np.random.default_rng(123)
            labels = np.unique(gid)
            keep = rng.choice(labels, min(cfg["max_groups"], labels.size), replace=False)
            sel = np.isin(gid, keep)
            y, X, gid = y[sel], X[sel], gid[sel]
        summary, arrays = run_mshot(y, X, gid, tau, seed, V=cfg["V"], reps=cfg["reps"], sizes=tuple(cfg["sizes"]),
                                    cap=cfg["cap"], min_groups=cfg["min_groups"], use_eb=cfg["use_eb"],
                                    extras=cfg["extras"], verbose=cfg["verbose"], name=name)
        base = stem(out, name, tau, seed)
        np.savez_compressed(base + ".npz", **arrays)
        with open(base + ".json", "w") as fh:
            json.dump(summary, fh, indent=1, default=float)
        return f"{name} tau={tau} seed={seed}: done in {time.time() - t0:.0f}s"
    except Exception as exc:
        import traceback
        with open(stem(out, name, tau, seed) + ".error.txt", "w") as fh:
            fh.write(traceback.format_exc())
        return f"{name} tau={tau} seed={seed}: FAILED ({type(exc).__name__}: {exc})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help=".npz written by experiments/prep_data.py")
    ap.add_argument("--name", default=None, help="dataset name in the output files (default: file name)")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.05, 0.5, 0.95])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--V", type=int, default=4)
    ap.add_argument("--reps", type=int, default=10, help="random (support, query) draws per group and size")
    ap.add_argument("--sizes", nargs="+", type=int, default=[1, 2, 3, 5, 10])
    ap.add_argument("--cap", type=int, default=30, help="rows per group used for fitting")
    ap.add_argument("--min-groups", type=int, default=40, help="smallest number of test groups of a fold for a size")
    ap.add_argument("--no-eb", action="store_true", help="skip the exact EB fit (faster; drops OS, MODE, EB, TEB, FAM_A)")
    ap.add_argument("--no-extras", action="store_true", help="skip STACK and AURORA")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    name = a.name or os.path.splitext(os.path.basename(a.data))[0]
    cfg = dict(V=a.V, reps=a.reps, sizes=a.sizes, cap=a.cap, min_groups=a.min_groups, use_eb=not a.no_eb,
               extras=not a.no_extras, verbose=a.workers <= 1, max_groups=None)
    taus, seeds = a.taus, a.seeds
    if a.smoke:
        cfg.update(V=2, reps=2, sizes=[1, 2, 3], max_groups=3000, min_groups=20)
        taus, seeds, name = [0.9], [0], name + "_smoke"
    os.makedirs(a.out, exist_ok=True)
    tasks = [(a.data, name, t, s, cfg, a.out) for s in seeds for t in taus
             if not os.path.exists(stem(a.out, name, t, s) + ".json")]
    print(f"{name}: {len(tasks)} runs to do, {a.workers} workers", flush=True)
    if a.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            print(one(t), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(min(a.workers, len(tasks))) as pool:
            for msg in pool.imap_unordered(one, tasks, chunksize=1):
                print(msg, flush=True)


if __name__ == "__main__":
    main()
