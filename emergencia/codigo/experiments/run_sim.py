"""Simulation study: every method on every design, level and replicate, with the cross-fitted protocol of v0.4.

Each run simulates G groups (training sizes 1, 2, 3, 5, 10, 30; 20 test rows per group), assigns the groups to V
folds, fits everything on the other folds, calibrates one conformal offset per training size on held-out groups
and reports, for each method, the excess pinball loss over the true conditional quantile (x100) and the coverage
by training size. All methods share folds, calibration subsets and offsets policy.

Output: one JSON line per (design, tau, replicate). The script is resumable: finished runs found in the output
file (and in the files of --done-from) are skipped.

Several machines can share one batch (added 3 Dec 2026): give them the same --claim-dir on a shared disk and
each its own --out. Before a run starts, its worker creates a claim file (atomic exclusive creation); a run already
claimed is left to whoever claimed it, so a faster machine simply takes more runs. After an interruption, launch
again with a NEW claim directory and --done-from pointing at all the output files, so that unfinished claims do not
block anything.

Examples
  python experiments/run_sim.py --out results/sim/sim.jsonl --workers 16
  python experiments/run_sim.py --designs normal t3 --taus 0.95 --reps 2 --out results/sim/test.jsonl
  python experiments/run_sim.py --smoke --out results/sim/smoke.jsonl          (about two minutes)

Status: not executed in this form. The loop reproduces prototypes/codigo/sim_gteb.py, which was run on
29 Nov 2026 for four designs, two levels and two replicates.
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
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

from designs import DESIGNS, simulate  # noqa: E402
from teb.mshot import run_static  # noqa: E402

CONFIG = dict(G=2000, ntest=20, V=5, min_cal=100, use_eb=True)


def seed_of(design, tau, rep):
    return 900000 + 1000 * rep + int(round(1000 * tau)) + 7919 * DESIGNS.index(design)


def claim(cfg, design, tau, rep):
    """True if this worker may run (design, tau, rep): no claim directory, or the claim file was created here."""
    folder = cfg.get("claim_dir")
    if not folder:
        return True
    try:
        fd = os.open(os.path.join(folder, f"{design}_tau{tau:g}_rep{rep}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.uname().nodename} {os.getpid()} {time.time():.0f}\n".encode())
    os.close(fd)
    return True


def one(task):
    design, tau, rep, cfg = task
    seed = seed_of(design, tau, rep)
    if not claim(cfg, design, tau, rep):
        return dict(design=design, tau=tau, rep=rep, seed=seed, skipped=True)
    t0 = time.time()
    try:
        d = simulate(design, tau, G=cfg["G"], ntest=cfg["ntest"], seed=seed)
        train, test = np.where(~d["is_test"])[0], np.where(d["is_test"])[0]
        res = run_static(d["y"], d["X"], d["gid"], train, test, tau, seed, qtrue=d["q"], V=cfg["V"],
                         min_cal=cfg["min_cal"], use_eb=cfg["use_eb"])
        methods = {}
        for nm, r in res["methods"].items():
            methods[nm] = dict(excess=100 * r["loss"], cov=r["cov"], cal_error=r["cal_error"], cov_by=r["cov_by"],
                               excess_by={k: 100 * v for k, v in r["loss_by"].items()})
        return dict(design=design, tau=tau, rep=rep, seed=seed, G=cfg["G"], methods=methods,
                    fold0={k: res["folds"][0].get(k) for k in ("sigma", "s2", "c_teb", "c_mode", "gamma", "pick",
                                                                "fam_a", "fam_b", "eb_converged")},
                    secs=time.time() - t0)
    except Exception as exc:                                    # keep the batch alive; the error is recorded
        import traceback
        return dict(design=design, tau=tau, rep=rep, seed=seed, error=f"{type(exc).__name__}: {exc}",
                    trace=traceback.format_exc(), secs=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=DESIGNS)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.1, 0.5, 0.9, 0.95])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--first-rep", type=int, default=0,
                    help="run the replicates first-rep, ..., reps - 1 (each one has its own seed, seed_of), so that "
                         "several machines can share the replicates without repeating any")
    ap.add_argument("--G", type=int, default=CONFIG["G"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results/sim/sim.jsonl")
    ap.add_argument("--no-eb", action="store_true", help="skip the exact EB fit (only BLUP, 2STEP, FAM_B, pooled)")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check that everything works")
    ap.add_argument("--claim-dir", default=None, help="shared folder of claim files, to split a batch between machines")
    ap.add_argument("--done-from", nargs="*", default=[], metavar="GLOB",
                    help="other output files whose finished runs are skipped too")
    a = ap.parse_args()
    cfg = dict(CONFIG, G=a.G, use_eb=not a.no_eb)
    if a.claim_dir:
        os.makedirs(a.claim_dir, exist_ok=True)
        cfg["claim_dir"] = os.path.abspath(a.claim_dir)
    designs, taus, reps = a.designs, a.taus, a.reps
    if a.smoke:
        cfg.update(G=500, min_cal=30)
        designs, taus, reps = ["normal", "group_scale"], [0.9], 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    done = set()
    import glob
    files = {a.out} | {f for pat in a.done_from for f in glob.glob(pat)}
    for path in sorted(f for f in files if os.path.exists(f)):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "error" not in r and "skipped" not in r and r.get("G") == cfg["G"]:
                done.add((r["design"], r["tau"], r["rep"]))
    first = 0 if a.smoke else a.first_rep
    tasks = [(d, t, k, cfg) for k in range(first, reps) for d in designs for t in taus if (d, t, k) not in done]
    print(f"{len(tasks)} runs to do ({len(done)} already done in {len(files)} file(s)), {a.workers} workers"
          + (f", claims in {a.claim_dir}" if a.claim_dir else ""), flush=True)
    if not tasks:
        return
    t0 = time.time()
    with open(a.out, "a") as fh:
        if a.workers <= 1:
            results = map(one, tasks)
            pool = None
        else:
            from multiprocessing import Pool
            pool = Pool(a.workers)
            results = pool.imap_unordered(one, tasks, chunksize=1)
        for i, r in enumerate(results, 1):
            if r.get("skipped"):                            # claimed by another worker or machine
                continue
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            if "error" in r:
                print(f"[{i}/{len(tasks)}] {r['design']} tau={r['tau']} rep={r['rep']} FAILED: {r['error']}", flush=True)
            else:
                m = r["methods"]
                show = " ".join(f"{k}={m[k]['excess']:.2f}" for k in ("TEB", "BLUP", "2STEP", "FAM") if k in m)
                print(f"[{i}/{len(tasks)}] {r['design']:18s} tau={r['tau']:<5} rep={r['rep']} ({r['secs']:.0f}s) {show} "
                      f"| total {time.time() - t0:.0f}s", flush=True)
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
