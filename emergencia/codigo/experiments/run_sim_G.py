"""Simulation by number of training groups (5 Dec 2026, Tomas: Table 1 of v0.8, tab:sim-by-G, and its appendix table
tab:sim; the protocol is the one of appendix D of v0.8).

Each replicate draws once, with the designs of experiments/designs.py and the seed of run_sim.seed_of, a sequence of
2,000 training groups, 1,000 calibration groups and 1,000 test groups (groups 0-1999, 2000-2999 and 3000-3999 of one
simulated dataset; every group has 1, 2, 3, 5, 10 or 30 rows and 20 more test rows, used only for the test groups).
The methods are fitted on the first G training groups, G in {25, 50, 100, 400, 2000}, so that the training sets are
nested; the calibration and the test groups are the same at every G. The support of a test row is the training set
of its group. The offset of size m comes from one random (m+1)-subset of each calibration group that has m + 1 rows,
when at least 100 groups have them; the other sizes share the pooled leave-one-out offset of teb.mshot.run_static.
The same subsets calibrate every method, each with its own scores.

Methods (experiments/run_sim_heads.py):
  heads on the fixed part of GPBoost with a linear fixed part (its --backbone GB), fitted on the G groups:
      FAM1_GB (HSS), AURORA_GB, AURORA_KNN_GB, DSET_GB, NPMLE_GB, and the controls pooled, BLUP, 2STEP and GBFIX;
  models refitted with the supports (--models): GPB-lin by default; LightGBM, CatBoost and Emb-MLP on request, each
      tuned on the G groups first when teb.blackbox.TUNE_GRID has a grid for it (as run_blackbox.py --tune);
  LQMM (--lqmm): the lqmm-type predictor of the main simulation (teb.rules_extra.add_lqmm on the exact EB fit of
      teb.pipeline.fit_fold), fitted on the G groups.
  closed-form heads on request (6 Dec 2026, Tomas: the t rule, the shrunken mean and HSS-tau with the same seeds):
      --heads TRULE MEAN FAMPT FAM1 --models gives TRULE_GB, MEAN_GB (the shrunken mean trained by the pinball
      loss), FAMPT_GB (HSS-tau, the shape fixed at p = tau) and HSS again, on the same data, calibration subsets,
      test rows, fit of GPBoost and training episodes as the default run (the episodes are the first draw of the
      stream of the heads; GPBoost on one thread). Write them to their own folder (results/sim_G_closed/, see
      emergencia/correr_extras.sh), so that the table of the default run does not read them;
      v0.8/scripts/sim_closed_table.py compares each with the HSS of its own record.
A refitted model sees, besides the G training groups, the supports of a batch of at most ceil(G / 4) new groups at a
time (test groups for the test rows, calibration subsets for the offsets): never more than a quarter of G, as a
fold of the cross-fitted runs (400 groups beside 1,600). Refitting once with every test support would give it, at
G = 25, the information of a thousand groups. With a batch as large as the whole set this is
run_sim_heads.score_refit, line for line.

A head or model that cannot be trained (Deep Sets skips the support sizes with fewer than 50 training episodes and
fails without any) predicts NaN: it is listed under "failed" with the error under "errors", and a table must leave
it out of that record.

Output: one JSON line per design, level, replicate and G ("Gtr"), in the format of run_sim.py. Resumable: the
records found in --out and in the files of --done-from are skipped; --claim-dir shares a batch as in run_sim.py.

  python experiments/run_sim_G.py --workers 30 --out results/sim_G/sim_G_x.jsonl         (everything, 30 replicates)
  python experiments/run_sim_G.py --designs t3 --taus 0.95 --first-rep 3 --reps 4 --Gtr 100 --workers 1 \
      --out results/sim_G/one.jsonl            (one task of cluster/sim_G_array.slurm)

Status: written on 5 Dec 2026; checked by tests/test_sim_G.py, which runs on the cluster (cluster/sim_G_test.slurm).
"""
import argparse
import glob
import json
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

import run_sim  # noqa: E402
import run_sim_heads as H  # noqa: E402
import teb.family_one as fo  # noqa: E402
import teb.heads_extra as hx  # noqa: E402
from designs import DESIGNS as ALL_DESIGNS, simulate  # noqa: E402
from teb import blackbox as bb  # noqa: E402
from teb.episodes import group_rows  # noqa: E402
from teb.stats import conformal_offset  # noqa: E402

DESIGNS = ("normal", "skewed_het", "t3", "group_scale", "locscale", "het_strong", "skew_effects")
TAUS = (0.1, 0.5, 0.9, 0.95)
GS = (25, 50, 100, 400, 2000)
N_TRAIN, N_CAL, N_TEST, NTEST_ROWS = 2000, 1000, 1000, 20
HEADS = ("AURORA", "DSET", "NPMLE", "FAM1")
ALL_HEADS = HEADS + ("TRULE", "MEAN", "FAMPT")     # the last three only on request (--heads)
MODELS = ("GPB-lin",)
ALL_MODELS = ("GPB-lin", "LightGBM", "CatBoost", "Emb-MLP")
LEAK = 4                                     # a refit sees at most ceil(G / LEAK) new groups besides the G
ERRORS = {}                                  # head or model -> error of the current run, filled by the guards below


class Failed:
    """A head that could not be trained: NaN predictions, and the error as its description."""

    def __init__(self, exc):
        self.error = f"{type(exc).__name__}: {exc}"

    def predict(self, R, *a, **k):
        return np.full(np.atleast_2d(np.asarray(R)).shape[0], np.nan)

    def describe(self):
        return dict(error=self.error)


def _nan(S):
    return np.full(np.asarray(S).shape[0], np.nan)


def guarded(name, fit, failed):
    """fit, but an exception gives failed(exc) and is noted in ERRORS[name]."""
    def f(*a, **k):
        try:
            return fit(*a, **k)
        except Exception as exc:
            ERRORS[name] = f"{type(exc).__name__}: {exc}"
            return failed(exc)
    f.original = fit
    return f


# run_sim_heads.fit_fold_heads imports these when it runs, so it gets the guarded versions
if not hasattr(hx.train_deepset_tuned, "original"):
    hx.train_deepset_tuned = guarded("DSET", hx.train_deepset_tuned, Failed)
    hx.aurora_heads = guarded("AURORA", hx.aurora_heads, lambda exc: (_nan, _nan))
    fo.train_one = guarded("FAM1", fo.train_one, Failed)


def makers(tau, seed):
    """The refitted models: GPB-lin and Emb-MLP as in run_sim_heads.makers, LightGBM and CatBoost of teb.blackbox."""
    out = dict(H.makers(tau, seed))
    out["LightGBM"] = lambda **kw: bb.LightGBMQuantile(tau, threads=1, seed=int(seed), **kw)
    out["CatBoost"] = lambda **kw: bb.CatBoostQuantile(tau, threads=1, seed=int(seed), **kw)
    return out


def names(heads=HEADS, models=MODELS, lqmm=False):
    """The methods of a record."""
    out = list(H.CONTROLS) + ["GBFIX"] + [h + "_GB" for h in heads] + list(models) + (["LQMM"] if lqmm else [])
    if "AURORA" in heads:
        out.append("AURORA_KNN_GB")
    return out


def batch_of(g):
    return max(1, math.ceil(g / LEAK))


def plan(gid, is_test, seed, n_train=N_TRAIN, n_cal=N_CAL, min_cal=100, cap=30):
    """The training sequence, calibration subsets, groups of the pooled offset and test tuples of one replicate, in
    the layout of run_sim_heads.plan (one "fold"; fit_groups holds the whole sequence, to be cut at G)."""
    gid, is_test = np.asarray(gid), np.asarray(is_test, bool)
    train_rows = np.where(~is_test)[0]
    labels, rows_tr = group_rows(gid[train_rows])
    rows_of = {lab: train_rows[r] for lab, r in zip(labels.tolist(), rows_tr)}
    train_g = [g for g in labels.tolist() if g < n_train]
    cal_g = [g for g in labels.tolist() if n_train <= g < n_train + n_cal]
    test_g = [g for g in labels.tolist() if g >= n_train + n_cal]
    test_rows = np.where(is_test & (gid >= n_train + n_cal))[0]
    test_gid = gid[test_rows]
    test_m = np.array([rows_of[g].size for g in test_gid.tolist()])
    rows_v = test_m >= 1
    ms = [int(m) for m in np.unique(test_m[rows_v])]
    cal = {}
    for m in ms:
        cand = [g for g in cal_g if rows_of[g].size >= m + 1]
        if len(cand) >= min_cal:
            rm = np.random.default_rng([int(seed), 0, m])
            cal[m] = np.stack([rm.choice(rows_of[g], size=m + 1, replace=False) for g in cand])
    uncal = [m for m in ms if m not in cal]
    by_n = {}
    if uncal:
        for g in cal_g:
            n = rows_of[g].size
            if max(min(uncal) + 1, 2) <= n <= cap + 1:
                by_n.setdefault(int(n), []).append(rows_of[g])
    tests = {}
    for m in ms:
        ti = np.where(rows_v & (test_m == m))[0]
        ug, inv = np.unique(test_gid[ti], return_inverse=True)
        tests[m] = (ti, np.stack([rows_of[g] for g in ug.tolist()]), inv)
    f = dict(v=0, fit_groups=[rows_of[g] for g in train_g], fold_groups=test_g, rows_v=rows_v, ms=ms, cal=cal,
             by_n=by_n, tests=tests)
    return dict(rows_of=rows_of, test_rows=test_rows, test_m=test_m, folds=[f], n_cal=len(cal_g), n_test=len(test_g))


def _chunks(n, b):
    return [(i, min(i + b, n)) for i in range(0, n, b)]


def score_refit_batched(name, make, kw, y, X, gid, rows_of, f, test_rows, tau, err, batch):
    """run_sim_heads.score_refit with at most `batch` new groups per refit: the test groups for their test rows, the
    calibration subsets of each calibrated size, the groups of the pooled offset (refit j of a batch leaves out the
    j-th row of each of its groups). With batch >= every set it is score_refit."""
    fit_rows = np.concatenate(f["fit_groups"])
    count = [0]

    def fitted(extra):
        model = make(**kw)
        train = np.concatenate([fit_rows] + [np.asarray(e).ravel() for e in extra])
        model.fit(X[train], y[train], gid[train])
        count[0] += 1
        return model

    test_gid = gid[test_rows]
    e = np.full(test_rows.size, np.nan)
    groups = list(f["fold_groups"])
    for a, b in _chunks(len(groups), batch):
        bg = groups[a:b]
        model = fitted([rows_of[g] for g in bg])
        sel = np.where(f["rows_v"] & np.isin(test_gid, bg))[0]
        rows = test_rows[sel]
        e[sel] = y[rows] - model.predict(X[rows], gid[rows])
    delta = {}
    for m, idx in f["cal"].items():
        scores = []
        for a, b in _chunks(len(idx), batch):
            sub = idx[a:b]
            model = fitted([sub[:, :m]])
            q = sub[:, m]
            scores.append(y[q] - model.predict(X[q], gid[q]))
        delta[m] = conformal_offset(np.concatenate(scores), tau)
    grp = [r for lst in f["by_n"].values() for r in lst]
    d_pool = 0.0
    if grp:
        scores = []
        for a, b in _chunks(len(grp), batch):
            bgrp = grp[a:b]
            for j in range(max(r.size for r in bgrp)):
                out = np.array([r[j] for r in bgrp if r.size > j])
                model = fitted([np.delete(r, j) if r.size > j else r for r in bgrp])
                scores.append(y[out] - model.predict(X[out], gid[out]))
        d_pool = conformal_offset(np.concatenate(scores), tau, finite=True)
    e_all = err.setdefault(name, np.full(test_rows.size, np.nan))
    for m in f["ms"]:
        ti = f["tests"][m][0]
        e_all[ti] = e[ti] - delta.get(m, d_pool)
    return dict(calibrated=sorted(int(m) for m in delta), pooled_groups=len(grp), refits=count[0], batch=int(batch))


def lqmm_scorer(y, X, gid, fit_groups, tau, sizes, seed, cap=30):
    """The lqmm-type predictor of the main simulation on the G groups (None, error if the exact EB fit fails)."""
    from teb.pipeline import fit_fold
    from teb.rules_extra import add_lqmm
    try:
        sc, info = fit_fold(y, X, gid, fit_groups, tau, sizes, np.random.default_rng([int(seed), 0, 1]), static=True,
                            use_eb=True, extras=False, cap=cap)
        sc = add_lqmm(sc, info, tau)
        if "LQMM" not in sc:
            return None, "no exact EB fit (no OS scorer or no sigma)"
        return sc["LQMM"], None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def evaluate(y, X, gid, tau, seed, qtrue, P, g, heads=HEADS, models=MODELS, lqmm=False, make=None, sizes=H.SIZES,
             cap=30, batch=None):
    """Every method fitted on the first g training groups of plan P. Returns dict(methods={name: metrics},
    failed={name: [0]}, errors={name: [[0, error]]}, log={...})."""
    y, X, gid = np.asarray(y, float), np.asarray(X, float), np.asarray(gid)
    test_rows = P["test_rows"]
    f0 = P["folds"][0]
    f = dict(f0, fit_groups=f0["fit_groups"][:g])
    make = make or makers(tau, seed)
    batch = batch or batch_of(g)
    err = {nm: np.full(test_rows.size, np.nan) for nm in names(heads, models, lqmm)}
    ERRORS.clear()
    t0 = time.time()
    sc, info = H.fit_fold_heads(y, X, gid, f["fit_groups"], tau, sizes, np.random.default_rng([int(seed), 0, 1]),
                                static=True, cap=cap, heads=heads, backbone="GB")
    info["heads_seconds"] = time.time() - t0
    if lqmm:
        t1 = time.time()
        s, msg = lqmm_scorer(y, X, gid, f["fit_groups"], tau, sizes, seed, cap)
        if s is not None:
            sc["LQMM"] = s
        else:
            ERRORS["LQMM"] = msg
        info["seconds"]["LQMM"] = time.time() - t1
    H.score_scorers(sc, f, y[test_rows], test_rows, tau, err)
    npm = info.get("npmle")
    if isinstance(npm, dict) and npm.get("error"):
        ERRORS["NPMLE"] = npm["error"]
    info["models"], info["tuned"] = {}, {}
    for name in models:
        t1 = time.time()
        kw = {}
        try:
            if name in bb.TUNE_GRID:
                kw, tlog = bb.tune(make[name], bb.TUNE_GRID[name], X, y, gid, f["fit_groups"], tau,
                                   np.random.default_rng([int(seed), 4242]))
                info["tuned"][name] = dict(kw, log=[[float(loss), k] for loss, k in tlog])
            d = score_refit_batched(name, make[name], kw, y, X, gid, P["rows_of"], f, test_rows, tau, err, batch)
        except Exception as exc:                                   # the other methods go on; this one has NaN
            d = dict(error=f"{type(exc).__name__}: {exc}")
            err[name][f["rows_v"]] = np.nan
            ERRORS[name] = d["error"]
        info["models"][name] = dict(d, seconds=time.time() - t1)
    failed = {nm: [0] for nm, e in err.items() if not np.isfinite(e[f["rows_v"]]).all()}
    errors = {nm: [[0, msg]] for nm, msg in ERRORS.items()}
    log = {k: info[k] for k in ("episodes", "seconds", "heads_seconds", "models", "tuned") if k in info}
    log.update(n_fit_groups=len(f["fit_groups"]), n_fit_rows=int(sum(len(r) for r in f["fit_groups"])),
               batch=int(batch), n_cal=P["n_cal"], n_test=P["n_test"], calibrated=sorted(int(m) for m in f["cal"]))
    if "gb" in info:
        log["gb_coef"] = info["gb"].get("coef")
    for k in ("dset", "fam1"):
        if k in info:
            log[k] = {j: info[k][j] for j in ("setting", "epochs", "criterion", "kind", "path", "theta", "error")
                      if j in info[k]}
    return dict(methods=H.metrics(err, y, qtrue, test_rows, P["test_m"], tau), failed=failed, errors=errors, log=log)


def simulate_rep(design, tau, rep, cfg):
    """The data of one replicate: training sequence, calibration and test groups in one simulated dataset."""
    seed = run_sim.seed_of(design, tau, rep)
    G = cfg["n_train"] + cfg["n_cal"] + cfg["n_test"]
    return seed, simulate(design, tau, G=G, ntest=NTEST_ROWS, seed=seed)


def claim(cfg, design, tau, rep, g):
    """run_sim.claim for a key with G."""
    folder = cfg.get("claim_dir")
    if not folder:
        return True
    try:
        fd = os.open(os.path.join(folder, f"{design}_tau{tau:g}_rep{rep}_G{g}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.uname().nodename} {os.getpid()} {time.time():.0f}\n".encode())
    os.close(fd)
    return True


def one(task):
    """One record: replicate (design, tau, rep), every method fitted on its first g training groups."""
    design, tau, rep, g, cfg = task
    seed = run_sim.seed_of(design, tau, rep)
    key = dict(design=design, tau=tau, rep=rep, seed=seed, G=cfg["n_train"], Gtr=g, n_cal=cfg["n_cal"],
               n_test=cfg["n_test"], protocol="sim_G")
    if not claim(cfg, design, tau, rep, g):
        return dict(key, skipped=True)
    t0 = time.time()
    try:
        _, d = simulate_rep(design, tau, rep, cfg)
        P = plan(d["gid"], d["is_test"], seed, cfg["n_train"], cfg["n_cal"], cfg["min_cal"])
        res = evaluate(d["y"], d["X"], d["gid"], tau, seed, d["q"], P, g, heads=tuple(cfg["heads"]),
                       models=tuple(cfg["models"]), lqmm=cfg["lqmm"])
        methods = {nm: dict(excess=100 * r["loss"], cov=r["cov"], cal_error=r["cal_error"], cov_by=r["cov_by"],
                            excess_by={k: 100 * v for k, v in r["loss_by"].items()}, n_test=r["n_test"])
                   for nm, r in res["methods"].items()}
        return dict(key, methods=methods, failed=res["failed"], errors=res["errors"], backbone="GB",
                    heads=list(cfg["heads"]), models=list(cfg["models"]), lqmm=cfg["lqmm"], log=res["log"],
                    secs=time.time() - t0)
    except Exception as exc:                                    # keep the batch alive; the error is recorded
        import traceback
        return dict(key, error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc(), secs=time.time() - t0)


def done_keys(paths, cfg):
    """(design, tau, rep, G) of the finished records of the given files with the same methods and group counts."""
    done = set()
    want = (cfg["n_train"], cfg["n_cal"], cfg["n_test"], list(cfg["heads"]), list(cfg["models"]), cfg["lqmm"])
    for path in sorted(set(paths)):
        if not os.path.exists(path):
            continue
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "error" in r or "skipped" in r or r.get("protocol") != "sim_G":
                continue
            if (r["G"], r["n_cal"], r["n_test"], r["heads"], r["models"], r["lqmm"]) == want:
                done.add((r["design"], r["tau"], r["rep"], r["Gtr"]))
    return done


def report(path, expect):
    """Seconds by part and failures of every record of a file; 0 if it has `expect` records and none has an error."""
    recs = [json.loads(x) for x in open(path)]
    for r in sorted(recs, key=lambda r: r["Gtr"]):
        if "error" in r:
            print(f"G={r['Gtr']}: ERROR {r['error']}")
            continue
        lg, m = r["log"], r["methods"]
        sec = {k: round(v) for k, v in lg["seconds"].items()}
        mod = {k: (round(v["seconds"]), v.get("refits")) for k, v in lg["models"].items()}
        print(f"{r['design']} tau={r['tau']} rep={r['rep']} G={r['Gtr']:4d}: {r['secs']:6.0f}s, heads {sec}, "
              f"models (s, refits) {mod}, failed {r['failed']}; "
              + " ".join(f"{k}={m[k]['excess']:.2f}" for k in ("FAM1_GB", "DSET_GB", "NPMLE_GB", "GPB-lin") if k in m),
              flush=True)
    # a refitted model or LQMM must not fail (a head may: Deep Sets with few groups)
    bad_model = [(r["Gtr"], nm) for r in recs if "error" not in r for nm in r["failed"]
                 if nm in r["models"] or nm == "LQMM"]
    if bad_model:
        print("failed models:", bad_model, flush=True)
    return 0 if len(recs) == expect and not any("error" in r for r in recs) and not bad_model else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--report":            # --report FILE N: the check of sim_G_test.slurm
        sys.exit(report(sys.argv[2], int(sys.argv[3])))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=ALL_DESIGNS)
    ap.add_argument("--taus", nargs="+", type=float, default=list(TAUS))
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--first-rep", type=int, default=0)
    ap.add_argument("--Gtr", nargs="+", type=int, default=list(GS), help="numbers of training groups")
    ap.add_argument("--models", nargs="*", choices=ALL_MODELS, default=list(MODELS))
    ap.add_argument("--heads", nargs="*", choices=ALL_HEADS, default=list(HEADS))
    ap.add_argument("--lqmm", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results/sim_G/sim_G.jsonl")
    ap.add_argument("--claim-dir", default=None)
    ap.add_argument("--done-from", nargs="*", default=[], metavar="GLOB")
    a = ap.parse_args()
    cfg = dict(n_train=N_TRAIN, n_cal=N_CAL, n_test=N_TEST, min_cal=100, heads=list(a.heads), models=list(a.models),
               lqmm=a.lqmm)
    if max(a.Gtr) > cfg["n_train"]:
        ap.error(f"G at most {cfg['n_train']}")
    if a.claim_dir:
        os.makedirs(a.claim_dir, exist_ok=True)
        cfg["claim_dir"] = os.path.abspath(a.claim_dir)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    files = {a.out} | {f for pat in a.done_from for f in glob.glob(pat)}
    done = done_keys(files, cfg)
    tasks = [(d, t, k, g, cfg) for k in range(a.first_rep, a.reps) for g in a.Gtr for d in a.designs for t in a.taus
             if (d, t, k, g) not in done]
    print(f"{len(tasks)} runs to do ({len(done)} already done in {len(files)} file(s)), {a.workers} workers"
          + (f", claims in {a.claim_dir}" if a.claim_dir else ""), flush=True)
    if not tasks:
        return
    t0 = time.time()
    with open(a.out, "a") as fh:
        if a.workers <= 1:
            results, pool = map(one, tasks), None
        else:
            from multiprocessing import Pool
            pool = Pool(a.workers)
            results = pool.imap_unordered(one, tasks, chunksize=1)
        for i, r in enumerate(results, 1):
            if r.get("skipped"):
                continue
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            head = f"[{i}/{len(tasks)}] {r['design']:12s} tau={r['tau']:<5} rep={r['rep']} G={r['Gtr']}"
            if "error" in r:
                print(f"{head} FAILED: {r['error']}", flush=True)
            else:
                m = r["methods"]
                show = " ".join(f"{k}={m[k]['excess']:.2f}" for k in ("FAM1_GB", "DSET_GB", "NPMLE_GB", "GPB-lin")
                                if k in m)
                bad = f" failed={r['failed']}" if r["failed"] else ""
                print(f"{head} ({r['secs']:.0f}s) {show}{bad} | total {time.time() - t0:.0f}s", flush=True)
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
