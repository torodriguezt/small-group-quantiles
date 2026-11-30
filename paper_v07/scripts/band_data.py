#!/usr/bin/env python3
"""Data of Figure 1: fitted 0.05 and 0.95 quantiles of a group seen once, as functions of its one observation.

Residuals r of a pooled least-squares fit, as for the one-shot curves (experiments/oneshot_curve.py). The groups are
split at random in three parts: fitting (1/2), calibration (1/4) and evaluation (1/4). On the fitting part, for each
level tau in {0.05, 0.95}:
  mode, mean   the quantile mixed model with an intercept only (asymmetric Laplace likelihood, Gaussian random
               intercept), scales by exact marginal likelihood (teb.core.fit_eb); the prediction for a group with one
               residual r1 is beta + mode or mean of the posterior of its effect. No recalibration.
  hss          the family trained by the loss of the task on leave-one-out episodes of sizes 1, 2, 3 and 5
               (teb.family_one.train_one), plus the conformal offset of size one from the calibration groups.
On the evaluation part, one random ordered pair (r1, r2) per group with at least two rows: coverage of each fitted
quantile and share of the r2 inside the band between the two.

  python scripts/band_data.py [--data ../repo/data/airbnb.npz] [--out figdata/band_airbnb.json]

With --curves, only HSS is fitted, at the levels 0.05, 0.5 and 0.95, and its rule for one observation is written on
a grid that spans the deciles of the one-shot curves (figdata/oneshot/<name>.json); the figure of those curves
overlays it:

  for d in airbnb wages auimport vehicles rossmann; do python scripts/band_data.py --curves --data ../repo/data/$d.npz; done
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "..", "repo"))

from teb.core import Groups, fit_eb  # noqa: E402
from teb.family import post_mean, post_mode  # noqa: E402
from teb.family_one import train_one  # noqa: E402

TAUS = (0.05, 0.95)
SIZES = (1, 2, 3, 5)


def episodes(r, rows, rng, sizes=SIZES):
    """ep[m] = (S, q): for each group with more than m rows, m + 1 random rows and their leave-one-out episodes."""
    ep = {}
    for m in sizes:
        S, q = [], []
        for g in rows:
            if g.size < m + 1:
                continue
            v = r[rng.choice(g, m + 1, replace=False)]
            for i in range(m + 1):
                S.append(np.delete(v, i))
                q.append(v[i])
        if q:
            ep[m] = (np.array(S), np.array(q))
    return ep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "..", "repo", "data", "airbnb.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figdata", "band_airbnb.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--curves", action="store_true", help="HSS only, three levels, for the figure of one-shot curves")
    a = ap.parse_args()
    name = os.path.basename(a.data)[:-4]
    taus = (0.05, 0.5, 0.95) if a.curves else TAUS
    if a.curves and a.out == ap.get_default("out"):
        a.out = os.path.join(ROOT, "figdata", "oneshot_hss", name + ".json")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    z = np.load(a.data, allow_pickle=False)
    y, X, gid = z["y"].astype(float), z["X"].astype(float), z["gid"]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    rng = np.random.default_rng(a.seed)
    ids = np.unique(gid)
    part = rng.permutation(ids.size) % 4                       # 0, 1: fitting; 2: calibration; 3: evaluation
    where = dict(zip(ids.tolist(), part.tolist()))
    lab = np.array([where[g] for g in gid.tolist()])
    order = np.argsort(gid, kind="stable")
    cuts = np.flatnonzero(np.diff(gid[order])) + 1
    rows = {k: [] for k in range(4)}
    for g in np.split(order, cuts):
        rows[int(lab[g[0]])].append(g)
    fit_rows = rows[0] + rows[1]
    pair = lambda gs: np.array([r[rng.choice(g, 2, replace=False)] for g in gs if g.size >= 2])    # noqa: E731
    cal, ev = pair(rows[2]), pair(rows[3])
    lo, hi = np.quantile(ev[:, 0], [0.01, 0.99])
    if a.curves:                                                # the range of the deciles of the one-shot curves
        dec = json.load(open(os.path.join(ROOT, "figdata", "oneshot", name + ".json")))["deciles"]
        lo, hi = min(d["mean_r1"] for d in dec), max(d["mean_r1"] for d in dec)
    grid = np.linspace(lo, hi, 121)
    ones = np.ones((r.size, 1))
    groups = Groups(gid, rows=np.concatenate(fit_rows))
    ep = episodes(r, fit_rows, rng)
    scale = float(np.concatenate([S.ravel() for S, _ in ep.values()]).std())
    out = dict(name=name, seed=a.seed, groups=int(ids.size), pairs_eval=int(ev.shape[0]),
               pairs_cal=int(cal.shape[0]), grid=grid.tolist(), rules={}, fit={}, coverage={})
    pred = {}
    for tau in taus:
        rule = train_one(ep, tau, scale, rng=np.random.default_rng(a.seed))
        K = cal.shape[0]
        score = np.sort(cal[:, 1] - rule.summary(cal[:, :1]))
        delta = float(score[min(K, int(np.ceil(tau * (K + 1)))) - 1])
        f = {"hss": lambda x: rule.summary(x[:, None]) + delta}
        key = f"{tau:g}"
        out["fit"][key] = dict(member=rule.describe(), offset=delta)
        if not a.curves:
            eb = fit_eb(r, ones, groups, tau)
            b, sigma, s2 = float(eb["beta"][0]), eb["sigma"], eb["s2"]
            f["mode"] = lambda x: b + post_mode((x - b)[:, None], tau, sigma, s2)
            f["mean"] = lambda x: b + post_mean((x - b)[:, None], tau, sigma, s2)
            out["fit"][key].update(beta=b, sigma=sigma, s2=s2, h=s2 / sigma, converged=bool(eb["converged"]))
        out["rules"][key] = {k: fn(grid).tolist() for k, fn in f.items()}
        pred[tau] = {k: fn(ev[:, 0]) for k, fn in f.items()}
        out["coverage"][key] = {k: float(np.mean(ev[:, 1] <= v)) for k, v in pred[tau].items()}
    kinds = list(pred[0.05])
    out["coverage"]["band"] = {k: float(np.mean((ev[:, 1] > pred[0.05][k]) & (ev[:, 1] <= pred[0.95][k]))) for k in kinds}
    out["width"] = {k: float(np.mean(pred[0.95][k] - pred[0.05][k])) for k in kinds}
    show = rng.choice(ev.shape[0], min(1500, ev.shape[0]), replace=False)
    out["points"] = ev[show].round(4).tolist()
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print(json.dumps({k: out[k] for k in ("pairs_eval", "pairs_cal", "coverage", "width")}, indent=1))
    for key, v in out["fit"].items():
        print(name, key, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k != "member"},
              "member:", v["member"]["kind"], [round(t, 3) for t in v["member"]["theta"]])


if __name__ == "__main__":
    main()
