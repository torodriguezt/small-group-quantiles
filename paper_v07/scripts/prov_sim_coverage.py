#!/usr/bin/env python3
"""Simulated raw coverage by support size, for the PROVISIONAL versions of Figures 1 and 5.

No real experiment has produced the raw coverage of each method yet, so this script computes it on simulated groups
(residual level, no covariates): y_gi = v_g + S_g e_gi with many small groups. For each design and level it fits
the exact ALD-Gaussian marginal likelihood on half of the groups, trains the family on the same half, and measures
on the other half the share of queries below the raw prediction (no conformal offset), by support size m:

  OS        the order statistic r_(ceil(tau m))                      (the locked mode; law k/(m+1))
  MODE_EB   exact posterior mode at the marginal-likelihood scales
  EB        exact posterior mean at the marginal-likelihood scales
  TEB       posterior mean with one temperature and one offset chosen by leave-one-out (v0.4)
  FAM       trained family with its trained intercept, one rule per support size

Writes figures/provisional/sim_coverage.json. These are simulations, not results of the paper.
Usage: python scripts/prov_sim_coverage.py [procs]
"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# the exploration code lives next to the v0.5 draft; look for it here first and then in the sibling folder
for _cand in (os.path.join(ROOT, "exploracion_v06", "codigo"), os.path.join(ROOT, "..", "v0.5", "exploracion_v06", "codigo")):
    if os.path.isdir(_cand):
        sys.path.insert(0, os.path.abspath(_cand))
        break
import lib6 as L                                             # noqa: E402  (also puts teb of v0.4 on the path)
from teb.core import Groups, fit_eb, posterior, select_c_delta  # noqa: E402

SIZES = (1, 2, 3, 4, 5, 6, 7, 11)
PROBS = (0.45, 0.15, 0.10, 0.07, 0.06, 0.05, 0.07, 0.05)
MS = (1, 2, 3, 4, 5, 6, 10)
DESIGNS = ("normal", "group_scale", "skewed")
TAUS = (0.05, 0.95)


def draw(design, G, rng):
    n = rng.choice(SIZES, G, p=PROBS)
    gid = np.repeat(np.arange(G), n)
    v = 0.8 * rng.standard_normal(G)
    N = gid.size
    if design == "normal":
        e = rng.standard_normal(N)
    elif design == "group_scale":
        e = np.exp(0.5 * rng.standard_normal(G))[gid] * rng.standard_normal(N)
    else:
        e = (rng.gamma(2.0, 1.0, N) - 2.0) / np.sqrt(2.0)
    return v[gid] + e, gid, n


def episodes(y, rows_by_g, m, rng, loo):
    S, q = [], []
    for rows in rows_by_g:
        if len(rows) >= m + 1:
            sub = y[rng.choice(rows, m + 1, replace=False)]
            if loo:
                for i in range(m + 1):
                    S.append(np.delete(sub, i))
                    q.append(sub[i])
            else:
                S.append(sub[:m])
                q.append(sub[m])
    return np.array(S).reshape(-1, m), np.array(q)


def cell(args):
    design, tau, seed = args
    rng = np.random.default_rng(seed)
    y, gid, n = draw(design, 40_000, rng)
    G = n.size
    train = rng.random(G) < 0.5
    order = np.argsort(gid, kind="stable")
    bounds = np.searchsorted(gid[order], np.arange(G + 1))
    rows_of = [order[bounds[g]:bounds[g + 1]] for g in range(G)]
    tr_rows = np.where(train[gid])[0]
    X = np.ones((y.size, 1))
    groups = Groups(gid, tr_rows)
    fit = fit_eb(y, X, groups, tau)
    b0, sig, s2 = float(fit["beta"][0]), fit["sigma"], fit["s2"]
    r = y - b0
    sel = select_c_delta(r, groups, tau, sig, s2)
    tr_g = [rows_of[g] for g in range(G) if train[g]]
    te_g = [rows_of[g] for g in range(G) if not train[g]]
    out = dict(design=design, tau=tau, sigma=sig, s2=s2, c_teb=sel["c"], by_m={})
    for m in MS:
        S, q = episodes(r, tr_g, m, rng, loo=True)
        St, qt = episodes(r, te_g, m, rng, loo=False)
        if len(q) > 20_000:
            keep = rng.choice(len(q), 20_000, replace=False)
            S, q = S[keep], q[keep]
        k = min(max(int(np.ceil(tau * m - 1e-12)), 1), m)
        po = posterior(St, tau, sig, s2)
        fam = L.fit_fam3w(S, q, tau, n_starts=3, maxiter=160)
        alpha = float(np.quantile(q - L.fam_rule(S, fam["theta"], tau), tau))
        preds = dict(OS=np.sort(St, axis=1)[:, k - 1], MODE_EB=po["mode"], EB=po["M"],
                     TEB=posterior(St, tau, sel["c"] * sig, s2)["M"] + sel["delta"],
                     FAM=L.fam_rule(St, fam["theta"], tau) + alpha)
        out["by_m"][str(m)] = dict(n=int(len(qt)), law=k / (m + 1.0),
                                   cov={name: float(np.mean(qt <= p)) for name, p in preds.items()})
    return out


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    jobs = [(d, t, 100 * i + int(100 * t)) for i, d in enumerate(DESIGNS) for t in TAUS]
    from multiprocessing import Pool
    with Pool(procs) as pool:
        res = pool.map(cell, jobs)
    path = os.path.join(ROOT, "figures", "provisional", "sim_coverage.json")
    json.dump(res, open(path, "w"), indent=1)
    for r in res:
        print(r["design"], r["tau"], "sigma=%.3f s2=%.3f c=%.2f" % (r["sigma"], r["s2"], r["c_teb"]),
              {m: {k: round(v, 3) for k, v in d["cov"].items()} for m, d in r["by_m"].items() if m in ("1", "3")})
