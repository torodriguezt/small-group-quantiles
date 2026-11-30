"""Smoke test of the v0.6 methods on synthetic data (about one or two minutes on one core).

Simulates groups that differ in location and in scale, with a nonlinear covariate effect, and runs the m-shot
benchmark with the scorers of v0.5 plus those of teb/pipeline_v06.py. Prints, for every support size, the pinball
loss of each method relative to the pooled predictor and its coverage after the size offset.

  python experiments/smoke_v06.py [--path p|c|pc] [--no-tree] [--groups 1500] [--tau 0.9]
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import numpy as np  # noqa: E402

import teb.mshot  # noqa: E402
from teb.pipeline_v06 import fit_fold_v06  # noqa: E402

teb.mshot.fit_fold = fit_fold_v06


def simulate(G, rng):
    n = rng.integers(2, 9, G)
    gid = np.repeat(np.arange(G), n)
    N = gid.size
    X = rng.normal(0, 1, (N, 3))
    v = rng.normal(0, 1, G)
    w = np.exp(0.5 * rng.normal(0, 1, G))
    y = 1.0 + X[:, 0] + np.sin(2.0 * X[:, 1]) + 0.5 * X[:, 1] * X[:, 2] + v[gid] + w[gid] * rng.normal(0, 1, N)
    return y, X, gid


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None)
    ap.add_argument("--no-tree", action="store_true")
    ap.add_argument("--groups", type=int, default=1500)
    ap.add_argument("--tau", type=float, default=0.9)
    a = ap.parse_args()
    if a.path:
        os.environ["TEB_V06_PATH"] = a.path
    if a.no_tree:
        os.environ["TEB_V06_TREE"] = "0"
    y, X, gid = simulate(a.groups, np.random.default_rng(7))
    t0 = time.time()
    summary, _ = teb.mshot.run_mshot(y, X, gid, a.tau, seed=0, V=2, reps=2, sizes=(1, 2, 3), min_groups=40, use_eb=True,
                                     extras=False, verbose=True, name="smoke")
    print(f"done in {time.time() - t0:.0f}s; methods: {summary['methods']}")
    for m, cell in summary["by_m"].items():
        base = cell["loss"]["pooled"]
        print(f"\nm = {m}: {cell['groups']} groups")
        for nm in summary["methods"]:
            print(f"  {nm:8s} rel. loss {100 * (cell['loss'][nm] / base - 1):+7.1f}%   coverage {cell['cov'][nm]:.3f}   raw {cell['raw_cov'][nm]:.3f}")
    v06 = summary["folds"][0]["v06"]
    print("\nfold 0:", {k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ('kind', 'theta', 'criterion') if kk in v}) for k, v in v06.items()})
