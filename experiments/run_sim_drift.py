"""Simulation for the kernel weights: do they help when the group effect drifts, and do they do no harm when it
does not?

Three designs, m-shot protocol of the real data (teb.mshot.run_mshot with the methods of teb.pipeline_v06), linear
backbones only (the covariate effect is linear, so a tree backbone has nothing to add):

  const   y = 1 + 2 x + 0.5 t + v_g + e                      the group effect is one number (exchangeable support)
  drift   y = 1 + 2 x + 0.5 t + 0.6 v_g + 0.8 w_g(t) + e     w_g an Ornstein-Uhlenbeck process in time (range 4 of 20)
  trend   y = 1 + 2 x + 0.5 t + 0.6 v_g + 0.8 b_g t + e      a random slope in time

x ~ U(0, 2); t is the standardized time of the row (each group has 3 to 12 rows at distinct times among 20);
v_g, b_g, e ~ N(0, 1). The group effect has variance one in the three designs.

Methods compared on the same episodes: FAM1_BB (no weights), FAMK_F (weights by distance in the backbone's
prediction), FAMK_Z (weights by distance in time), FAMK (the one with the smallest training criterion).

  python experiments/run_sim_drift.py --out results/sim_drift/sim.jsonl --workers 6       (resumable)
  python experiments/run_sim_drift.py --out results/sim_drift/sim.jsonl --summary

Reading. The criterion written in docs/HELDOUT.md and in the notes of 30 Nov 2026: in `const` the weighted rules
must match FAM1_BB (no harm); in `drift` and `trend` they should beat it.
"""
import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TEB_V06_KERNEL"] = "F,Z"
os.environ["TEB_V06_INDEX_COL"] = "2"          # column of the standardized time in X
os.environ["TEB_V06_BACKBONES"] = ""           # linear backbones only
os.environ["TEB_V06_RULES"] = "0"
os.environ["TEB_V06_ABLATE"] = "0"
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import numpy as np  # noqa: E402

import teb.mshot  # noqa: E402
from teb.pipeline_v06 import fit_fold_v06  # noqa: E402

teb.mshot.fit_fold = fit_fold_v06

DESIGNS = ("const", "drift", "trend")
SIZES = (1, 2, 3, 5, 10)
METHODS = ("BLUP", "TEB", "FAM", "FAM1_BB", "FAMK_F", "FAMK_Z", "FAMK")
T, RANGE = 20, 4.0


def simulate(design, G, rng):
    n = rng.integers(3, 13, G)
    gid = np.repeat(np.arange(G), n)
    N = gid.size
    tt = np.concatenate([rng.choice(T, k, replace=False) for k in n]).astype(float)
    ts = (tt - (T - 1) / 2.0) / np.sqrt((T * T - 1) / 12.0)
    x = rng.uniform(0, 2, N)
    v = rng.standard_normal(G)
    if design == "const":
        u = v[gid]
    elif design == "drift":
        grid = np.arange(T)
        chol = np.linalg.cholesky(np.exp(-np.abs(grid[:, None] - grid[None, :]) / RANGE) + 1e-10 * np.eye(T))
        w = rng.standard_normal((G, T)) @ chol.T
        u = 0.6 * v[gid] + 0.8 * w[gid, tt.astype(int)]
    elif design == "trend":
        u = 0.6 * v[gid] + 0.8 * rng.standard_normal(G)[gid] * ts
    else:
        raise ValueError(design)
    y = 1.0 + 2.0 * x + 0.5 * ts + u + rng.standard_normal(N)
    X = np.column_stack([np.ones(N), (x - 1.0) / np.sqrt(1.0 / 3.0), ts])
    return y, X, gid


def one(task):
    design, tau, rep, G = task
    t0 = time.time()
    seed = 31000 + 1000 * DESIGNS.index(design) + 10 * rep + int(round(100 * tau)) * 7
    y, X, gid = simulate(design, G, np.random.default_rng(seed))
    summary, arr = teb.mshot.run_mshot(y, X, gid, tau, seed, V=4, reps=5, sizes=SIZES, min_groups=40, use_eb=True,
                                       extras=False, verbose=False, name=design)
    names = list(arr["methods"])
    out = dict(design=design, tau=tau, rep=rep, G=G, rows=int(y.size), by_m={}, seconds=None)
    for m, cell in summary["by_m"].items():
        L = arr[f"L_{m}"]
        base = cell["loss"]["pooled"]
        rec = dict(groups=cell["groups"], rel={k: 100 * (cell["loss"][k] / base - 1) for k in METHODS if k in cell["loss"]},
                   cov={k: cell["cov"][k] for k in ("FAM1_BB", "FAMK_F", "FAMK_Z", "FAMK") if k in cell["cov"]}, paired={})
        if "FAM1_BB" in names:
            ref = L[:, names.index("FAM1_BB")]
            for k in ("FAMK_F", "FAMK_Z", "FAMK"):
                if k in names:
                    d = L[:, names.index(k)] - ref                       # group-level loss difference, same episodes
                    rec["paired"][k] = dict(diff_pct=float(100 * d.mean() / ref.mean()),
                                            z=float(d.mean() / (d.std(ddof=1) / np.sqrt(d.size) + 1e-300)))
        out["by_m"][int(m)] = rec
    out["kernel"] = {k: [f["v06"].get(k, {}).get(q) for f in summary["folds"]] for k in ("famk_f", "famk_z") for q in ("floor",)}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def summary(path):
    rows = [json.loads(line) for line in open(path)]
    print(f"{len(rows)} runs")
    for d in DESIGNS:
        rr = [r for r in rows if r["design"] == d]
        if not rr:
            continue
        print(f"\n== {d}: {len(rr)} runs. Pinball loss relative to pooled (%), mean over levels and replicates; paired difference "
              f"with FAM1_BB in % of its loss (negative: the weights help) and share of runs with |z| > 2")
        print("   m   " + "".join(f"{k:>9s}" for k in METHODS) + "   F-BB (%)  sig.better/worse   Z-BB (%)  sig.better/worse")
        for m in SIZES:
            cells = [r["by_m"][str(m)] for r in rr if str(m) in r["by_m"]]
            if not cells:
                continue
            line = f"  {m:2d}   " + "".join(f"{np.mean([c['rel'][k] for c in cells if k in c['rel']]):9.1f}" for k in METHODS)
            for k in ("FAMK_F", "FAMK_Z"):
                pp = [c["paired"][k] for c in cells if k in c["paired"]]
                line += f"   {np.mean([p['diff_pct'] for p in pp]):+7.2f}   {sum(p['z'] < -2 for p in pp):3d} / {sum(p['z'] > 2 for p in pp):<3d} of {len(pp):<3d}"
            print(line)
        dev = max(abs(c["cov"][k] - r["tau"]) for r in rr for c in r["by_m"].values() for k in c["cov"])
        print(f"   largest coverage deviation after the size offset: {dev:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/sim_drift/sim.jsonl")
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=DESIGNS)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.05, 0.5, 0.95])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--G", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(a.out)
        sys.exit(0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["design"], r["tau"], r["rep"]))
    tasks = [(d, t, r, a.G) for r in range(a.reps) for d in a.designs for t in a.taus if (d, t, r) not in done]
    print(f"{len(tasks)} runs to do ({len(done)} done), {a.workers} workers", flush=True)
    from multiprocessing import Pool
    with Pool(min(a.workers, max(len(tasks), 1))) as pool, open(a.out, "a") as fh:
        for r in pool.imap_unordered(one, tasks, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['design']} tau={r['tau']} rep={r['rep']}: {r['seconds']}s", flush=True)
