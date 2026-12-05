"""Simulation add-on of 5 Dec 2026 (decision of Tomas: the same competitors in the simulation as on the data).

On the designs, levels, replicates, folds, calibration subsets and test rows of experiments/run_sim_v06.py
(results/sim_v06: run_sim.seed_of and teb.mshot.run_static), it adds

  heads on the linear backbone of the simulation, the one of TRULE, GBM_OS and FAM1_B in teb/pipeline_v06.py (support
  on the residuals of the Gaussian mixed model, query on the two-step fixed part):
    AURORA, AURORA_KNN  Aurora with the pinball loss, linear and nearest neighbours (teb.heads_extra.aurora_heads), one
                        rule per support size with episodes; a support larger than every trained size (30, where the
                        fitting groups give 29 at most) gets the mean of the rule of the largest trained size over its
                        sub-supports of that size
    DSET                Deep Sets with its grid of settings (teb.heads_extra.train_deepset_tuned)
    NPMLE               the NPMLE of the joint law of location and scale (teb.heads_stat), on the residuals of the
                        mixed model for the support and the query, as in experiments/run_addon2.py
  models refitted with the supports:
    GPB-lin             GPBoost with a linear fixed part, a random intercept per group and the refined likelihood of
                        the competitor on the data (asymmetric_laplace_ssn_alm); linear is the true form here
    Emb-MLP             the embedding network, its weight decay tuned on fold 0 as run_blackbox.py --tune does
  and three controls, recomputed: pooled, BLUP and 2STEP, which must equal those of results/sim_v06 for the merge
  (experiments/merge_sim_heads.py).

With --backbone GB (5 Dec 2026, asked by Tomas "just in case"), every head sits instead on the fixed part of GPBoost,
as on the data: GPBoost with a linear fixed part, a random intercept and the refined likelihood at level tau (the
model of GPB-lin), fitted on the fit rows of the fold; the support and the query are both scored on y minus its
fixed part (two coefficients: no cross-fitting, as for the other linear backbones of the simulation). The methods are
those of the data table, with the suffix _GB: GBFIX (the fixed part plus a constant), MEAN_GB, FAM1_GB (HSS), TRULE_GB,
AURORA_GB, AURORA_KNN_GB, DSET_GB and NPMLE_GB, trained on the same episodes as the heads of the default run (the
first draw of the same stream). No refitted model: those do not depend on the backbone.
The head FAMPT (6 Dec 2026, only through experiments/run_sim_G.py --heads) is HSS-tau, the family with its shape fixed
at p = tau and the two scales trained (experiments/main_closed.train_fixed_shape, FAMPT_GB on the data); it is fitted
after every other head, so that adding it changes none of them.

The heads take their training episodes and random numbers from a stream of their own, so nothing of the main run
changes, and only the cheap linear fits of teb.pipeline.fit_fold are repeated (not the exact EB fit). The closed-form
heads get the calibration of run_static: one random (m+1)-subset per held-out group for the sizes with at least
min_cal groups, the pooled leave-one-out scores for the other sizes. A refitted model scores a subset only after a
refit, so on every fold it is refitted once with every training row of the groups of the fold (scored on their test
rows), once per calibrated size with the first m rows of the same (m+1)-subsets (the last row scored), and, for the
pooled offset, once per row position j with the j-th row of every group of that offset left out (and scored): its
scores come from the same leave-one-out episodes as those of the heads.

Same options and output format as experiments/run_sim.py (one JSON line per design, level and replicate; resumable;
--claim-dir shares a batch between nodes), plus --backbone, --heads and --models.

  python experiments/run_sim_heads.py --reps 30 --out results/sim_heads/sim_heads_$(hostname).jsonl --workers 30
  python experiments/run_sim_heads.py --backbone GB --models --reps 30 --out results/sim_heads_gb/x.jsonl --workers 30
  python experiments/run_sim_heads.py --smoke --out results/sim_heads/smoke.jsonl --workers 1

Status: tested on small simulations only (tests/test_sim_heads.py).
"""
import argparse
import itertools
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
from designs import simulate  # noqa: E402
from teb import blackbox as bb  # noqa: E402
from teb.baselines import lmm_fit, qr_smooth  # noqa: E402
from teb.episodes import episode_index, forecast_time, group_rows, loo_index  # noqa: E402
from teb.pipeline import Scorer  # noqa: E402
from teb.stats import check_loss, conformal_offset  # noqa: E402

HEADS = ("AURORA", "DSET", "NPMLE")                              # on backbone B (TRULE and FAM1_B are in sim_v06)
HEADS_GB = ("AURORA", "DSET", "NPMLE", "TRULE", "MEAN", "FAM1")   # on GB: the heads of the data table
MODELS = ("GPB-lin", "Emb-MLP")
CONTROLS = ("pooled", "BLUP", "2STEP")
SIZES = (1, 2, 3, 5, 10)                     # teb.mshot.DEFAULT_SIZES: what run_static passes to fit_fold
OPT = dict(heads=HEADS, models=MODELS, backbone="B")   # set by main(), which also puts it in the environment (ENV) for
ENV = "TEB_SIM_HEADS"                                  # worker processes started by spawn, which do not inherit OPT


def options():
    """The options of this run: those that main() put in the environment, else OPT."""
    env = os.environ.get(ENV)
    return json.loads(env) if env else OPT


class GPBoostLinearRefined(bb.GPBoostLinear):
    """teb.blackbox.GPBoostLinear with the refined likelihood of the competitor on the data (_ssn_alm)."""

    def __init__(self, tau, threads=1, refine="ssn_alm"):
        super().__init__(tau, "fl", threads)
        self.refine, self.name = refine, "GPB-lin"

    def fit(self, X, y, g):
        import gpboost as gpb
        from scipy.linalg import qr
        self.model = gpb.GPModel(group_data=np.asarray(g), likelihood=f"asymmetric_laplace_{self.refine}",
                                 likelihood_additional_param=self.tau, num_parallel_threads=self.threads)
        X = np.asarray(X, float)
        _, r, piv = qr(X, mode="economic", pivoting=True)        # as GPBoostLinear: drop dependent columns
        d = np.abs(np.diag(r))
        self.cols = np.sort(piv[: int(np.sum(d > 1e-8 * d[0]))])
        self.model.fit(y=np.asarray(y, float), X=X[:, self.cols], params=dict(trace=False))
        return self


def makers(tau, seed):
    return {"GPB-lin": lambda **kw: GPBoostLinearRefined(tau, **kw),
            "Emb-MLP": lambda **kw: bb.EmbeddingNet(tau, additive=False, seed=int(seed), threads=1, **kw)}


def linear_parts(y, X, gid, fit_rows, tau):
    """The fixed parts of teb.pipeline.fit_fold, line for line: residuals of the pooled fit, of the mixed model and of
    the two-step fixed part, the variance ratio of the mixed model and the coefficient of the two-step encoding."""
    beta_q = qr_smooth(X[fit_rows], y[fit_rows], tau)
    rq = y - X @ beta_q
    lf = lmm_fit(y, X, gid, fit_rows)
    rl = y - X @ lf["beta"]
    gam = float(lf["gamma"])

    def shrink(m):
        return m * gam / (1.0 + m * gam)

    _, inv, nn = np.unique(gid[fit_rows], return_inverse=True, return_counts=True)
    Sg = np.bincount(inv, weights=rl[fit_rows], minlength=nn.size)
    mo = nn[inv] - 1
    enc = shrink(mo) * np.where(mo > 0, (Sg[inv] - rl[fit_rows]) / np.maximum(mo, 1), 0.0)
    a2 = qr_smooth(np.column_stack([X[fit_rows], enc]), y[fit_rows], tau)
    r2 = y - X @ a2[:-1]
    return rq, rl, r2, gam, float(a2[-1])


def any_size(summ, trained, cap=64):
    """summ for every support size: a size without a rule gets the mean of the rule of the largest smaller trained
    size over its sub-supports of that size (all of them up to `cap`, else `cap` of them, always the same)."""
    trained = sorted(int(m) for m in trained)

    def f(S):
        S = np.asarray(S)
        m = S.shape[1]
        if m in trained or m < trained[0]:
            return summ(S)
        k = max(t for t in trained if t < m)
        if math.comb(m, k) <= cap:
            subs = [list(c) for c in itertools.combinations(range(m), k)]
        else:
            r = np.random.default_rng([m, k])
            subs = [sorted(r.choice(m, k, replace=False).tolist()) for _ in range(cap)]
        return np.mean([summ(S[:, c]) for c in subs], axis=0)

    return f


def gpboost_fixed(y, X, gid, fit_rows, tau):
    """y minus the fixed part of GPBoost with a linear fixed part (GPBoostLinearRefined), fitted on the fit rows, and
    its coefficients."""
    gb = GPBoostLinearRefined(tau).fit(X[fit_rows], y[fit_rows], gid[fit_rows])
    coef = gb.model.get_coef()
    beta = np.asarray(getattr(coef, "values", coef), float).ravel()
    return y - X[:, gb.cols] @ beta, dict(coef=beta.tolist(), cols=gb.cols.tolist())


def fit_fold_heads(y, X, gid, fit_groups, tau, sizes, rng, static=True, cap=30, heads=HEADS, backbone="B", **kw):
    """The controls and the heads of `heads` on one fold, with the signature and return value of
    teb.pipeline.fit_fold. backbone "B": support on the mixed-model residuals, query on the two-step fixed part, names
    without suffix; "GB": support and query on y minus the fixed part of GPBoost, names with the suffix _GB, and GBFIX."""
    from teb.heads_extra import aurora_heads, train_deepset_tuned
    from teb.heads_stat import fit_heads
    y, X, gid = np.asarray(y, float), np.asarray(X, float), np.asarray(gid)
    fit_groups = [np.asarray(r) for r in fit_groups if len(r) > 0]
    fit_rows = np.concatenate(fit_groups)
    rq, rl, r2, gam, coef2 = linear_parts(y, X, gid, fit_rows, tau)

    def shrink(m):
        return m * gam / (1.0 + m * gam)

    sc = {"pooled": Scorer("pooled", lambda m: rq, lambda S: np.zeros(np.asarray(S).shape[0])),
          "BLUP": Scorer("BLUP", lambda m: rl, lambda S: shrink(S.shape[1]) * rl[S].mean(axis=1)),
          "2STEP": Scorer("2STEP", lambda m: r2, lambda S: coef2 * shrink(S.shape[1]) * rl[S].mean(axis=1))}
    hrng = np.random.Generator(rng.bit_generator.jumped(3))              # a stream of their own
    ep = episode_index([r for r in fit_groups if r.size >= 2], hrng, small_m=tuple(sizes), loo_other=static, cap=cap,
                       max_per_m=3000, time=forecast_time(X))
    info = dict(episodes={int(m): int(q.size) for m, (S, q) in ep.items()}, seconds={}, backbone=backbone)
    if backbone == "B":
        sup, qry, sup_np, suf = rl, r2, rl, ""               # the NPMLE as in run_addon2.py: the mixed model for both
    elif backbone == "GB":
        t0 = time.time()
        rt, info["gb"] = gpboost_fixed(y, X, gid, fit_rows, tau)
        info["seconds"]["GB"] = time.time() - t0
        sup, qry, sup_np, suf = rt, rt, rt, "_GB"
        off = float(np.quantile(rt[fit_rows], tau))
        sc["GBFIX"] = Scorer("GBFIX", lambda m: rt, lambda S: np.full(np.asarray(S).shape[0], off))
    else:
        raise ValueError(f"backbone {backbone}: use B or GB")
    scale = float(np.std(sup[fit_rows])) or 1.0
    res = {m: (sup[S], qry[q]) for m, (S, q) in ep.items()}

    def add(name, summ):
        sc[name + suf] = Scorer(name + suf, lambda m: qry, summ)

    if "AURORA" in heads:
        t0 = time.time()
        trained = sorted(int(m) for m in ep)
        lin, knn = aurora_heads(ep, sup, qry, gid, tau, hrng, trained)
        add("AURORA", any_size(lin, trained))
        add("AURORA_KNN", any_size(knn, trained))
        info["seconds"]["AURORA"] = time.time() - t0
    if "DSET" in heads:
        t0 = time.time()
        ds = train_deepset_tuned(res, tau, scale, groups={m: gid[q] for m, (S, q) in ep.items()}, rng=hrng)
        add("DSET", lambda S: ds.predict(sup[np.asarray(S)]))
        info["dset"] = ds.describe()
        info["seconds"]["DSET"] = time.time() - t0
    if "NPMLE" in heads:
        t0 = time.time()
        summ, d = fit_heads(sup_np, gid, fit_rows, tau, rng=hrng, which=("NPMLE",), safe=True)["NPMLE"]
        info["npmle"] = d
        if summ is not None:
            sc["NPMLE" + suf] = Scorer("NPMLE" + suf, lambda m: sup_np, summ)
        info["seconds"]["NPMLE"] = time.time() - t0
    if "TRULE" in heads:
        from teb.rules_extra import train_t
        t0 = time.time()
        tr = train_t(res, tau, scale, rng=hrng)
        add("TRULE", lambda S: tr.predict(sup[np.asarray(S)]))
        info["trule"] = tr.describe()
        info["seconds"]["TRULE"] = time.time() - t0
    if "MEAN" in heads:
        from teb.family_one import train_linear
        t0 = time.time()
        mean = train_linear(res, tau, rng=hrng)
        add("MEAN", lambda S: mean.predict(sup[np.asarray(S)]))
        info["mean"] = mean.describe()
        info["seconds"]["MEAN"] = time.time() - t0
    if "FAM1" in heads:
        from teb.family_one import DEFAULT_PATH, train_one
        t0 = time.time()
        fam = train_one(res, tau, scale, path=DEFAULT_PATH, rng=hrng)
        add("FAM1", lambda S: fam.predict(sup[np.asarray(S)]))
        info["fam1"] = fam.describe()
        info["seconds"]["FAM1"] = time.time() - t0
    if "FAMPT" in heads:                     # 6 Dec 2026: HSS-tau, the shape fixed at p = tau (main_closed.FAMPT_GB);
        from main_closed import train_fixed_shape    # last, so that it leaves the stream of the other heads untouched
        t0 = time.time()
        fpt = train_fixed_shape(res, tau, scale, rng=hrng)
        add("FAMPT", lambda S: fpt.predict(sup[np.asarray(S)]))
        info["fampt"] = fpt.describe()
        info["seconds"]["FAMPT"] = time.time() - t0
    return sc, info


def plan(gid, train_rows, test_rows, seed, V=5, min_cal=100, cap=30):
    """The folds, calibration subsets, groups of the pooled offset and test tuples of teb.mshot.run_static, from the
    same random numbers."""
    gid = np.asarray(gid)
    labels, rows_tr = group_rows(gid[train_rows])
    rows_of = {lab: train_rows[r] for lab, r in zip(labels.tolist(), rows_tr)}
    ntr = {lab: int(r.size) for lab, r in rows_of.items()}
    rng = np.random.default_rng([int(seed), 5])
    all_labels = np.unique(np.concatenate([labels, np.unique(gid[test_rows])]))
    fold_of = dict(zip(all_labels[rng.permutation(all_labels.size)].tolist(),
                       (np.arange(all_labels.size) % V).tolist()))
    test_g = gid[test_rows]
    test_m = np.array([ntr.get(g, 0) for g in test_g.tolist()])
    test_fold = np.array([fold_of[g] for g in test_g.tolist()])
    folds = []
    for v in range(V):
        fit_groups = [rows_of[g] for g in labels.tolist() if fold_of[g] != v]
        fold_groups = [g for g in labels.tolist() if fold_of[g] == v]
        sizes_v = np.array([ntr[g] for g in fold_groups], dtype=int)
        rows_v = (test_fold == v) & (test_m >= 1)
        ms = [int(m) for m in np.unique(test_m[rows_v])]
        cal = {}
        for m in ms:
            cand = [g for g, n in zip(fold_groups, sizes_v) if n >= m + 1]
            if len(cand) >= min_cal:
                rm = np.random.default_rng([int(seed), v, m])
                cal[m] = np.stack([rm.choice(rows_of[g], size=m + 1, replace=False) for g in cand])
        uncal = [m for m in ms if m not in cal]
        by_n = {}
        if uncal:
            for g, n in zip(fold_groups, sizes_v):
                if n >= max(min(uncal) + 1, 2) and n <= cap + 1:
                    by_n.setdefault(int(n), []).append(rows_of[g])
        tests = {}
        for m in ms:
            ti = np.where(rows_v & (test_m == m))[0]
            ug, inv = np.unique(test_g[ti], return_inverse=True)
            tests[m] = (ti, np.stack([rows_of[g] for g in ug.tolist()]), inv)
        folds.append(dict(v=v, fit_groups=fit_groups, fold_groups=fold_groups, rows_v=rows_v, ms=ms, cal=cal,
                          by_n=by_n, tests=tests))
    return dict(rows_of=rows_of, test_m=test_m, folds=folds)


def score_scorers(scorers, f, y_test_rows, test_rows, tau, err):
    """Errors after the offsets of every scorer on the test rows of fold f, as run_static computes them."""
    pooled = [loo_index(np.stack(lst)) for lst in f["by_n"].values()]
    for nm, s in scorers.items():
        delta = {m: conformal_offset(s.score(idx[:, :m], idx[:, m]), tau) for m, idx in f["cal"].items()}
        d_pool = conformal_offset(np.concatenate([s.score(S, q) for S, q in pooled]), tau, finite=True) \
            if pooled else 0.0
        e_all = err.setdefault(nm, np.full(y_test_rows.size, np.nan))
        for m in f["ms"]:
            ti, Sg, inv = f["tests"][m]
            e_all[ti] = s.qres(m)[test_rows[ti]] - s.summ(Sg)[inv] - delta.get(m, d_pool)


def score_refit(name, make, kw, y, X, gid, P, f, test_rows, tau, err):
    """Errors after the offsets of a model refitted with the supports, on the test rows of fold f."""
    fit_rows = np.concatenate(f["fit_groups"])

    def fitted(extra):
        model = make(**kw)
        train = np.concatenate([fit_rows] + [np.asarray(e).ravel() for e in extra])
        model.fit(X[train], y[train], gid[train])
        return model

    rows = test_rows[f["rows_v"]]
    model = fitted([P["rows_of"][g] for g in f["fold_groups"]])     # every training row of the groups of the fold
    e = np.full(test_rows.size, np.nan)
    e[f["rows_v"]] = y[rows] - model.predict(X[rows], gid[rows])
    delta = {}
    for m, idx in f["cal"].items():
        model = fitted([idx[:, :m]])
        q = idx[:, m]
        delta[m] = conformal_offset(y[q] - model.predict(X[q], gid[q]), tau)
    d_pool, n_pool = 0.0, 0
    if f["by_n"]:                          # refit j leaves out the j-th row of every group: all the leave-one-out
        grp = [r for lst in f["by_n"].values() for r in lst]           # episodes of the heads, once each
        scores = []
        for j in range(max(r.size for r in grp)):
            out = np.array([r[j] for r in grp if r.size > j])
            model = fitted([np.delete(r, j) if r.size > j else r for r in grp])
            scores.append(y[out] - model.predict(X[out], gid[out]))
        n_pool = len(scores)
        d_pool = conformal_offset(np.concatenate(scores), tau, finite=True)
    e_all = err.setdefault(name, np.full(test_rows.size, np.nan))
    for m in f["ms"]:
        ti = f["tests"][m][0]
        e_all[ti] = e[ti] - delta.get(m, d_pool)
    return dict(calibrated=sorted(int(m) for m in delta), pooled_groups=int(sum(len(v) for v in f["by_n"].values())),
                pooled_refits=n_pool)


def metrics(err, y, qtrue, test_rows, test_m, tau):
    """The metrics of run_static for every method."""
    ref = check_loss(y[test_rows] - qtrue[test_rows], tau)
    ok = test_m >= 1
    sizes_present = [int(m) for m in np.unique(test_m[ok])]
    w = {m: float(np.mean(test_m[ok] == m)) for m in sizes_present}
    out = {}
    for nm, e in err.items():
        valid = ok & np.isfinite(e)
        loss = check_loss(e, tau) - ref
        cov_by = {m: float(np.mean(e[valid & (test_m == m)] <= 0)) for m in sizes_present
                  if (valid & (test_m == m)).any()}
        loss_by = {m: float(np.mean(loss[valid & (test_m == m)])) for m in cov_by}
        out[nm] = dict(loss=float(np.mean(loss[valid])) if valid.any() else float("nan"),
                       cov=float(np.mean(e[valid] <= 0)) if valid.any() else float("nan"),
                       cal_error=float(sum(w[m] * abs(cov_by[m] - tau) for m in cov_by)),
                       cov_by={int(m): c for m, c in cov_by.items()}, loss_by={int(m): c for m, c in loss_by.items()},
                       n_test=int(valid.sum()))
    return out


def evaluate(y, X, gid, train_rows, test_rows, tau, seed, qtrue, V=5, min_cal=100, sizes=SIZES, cap=30, heads=HEADS,
             models=MODELS, make=None, backbone="B"):
    """Every head and model on one simulated dataset. Returns dict(methods={name: metrics}, folds=[log...])."""
    y, X, gid = np.asarray(y, float), np.asarray(X, float), np.asarray(gid)
    train_rows, test_rows = np.asarray(train_rows), np.asarray(test_rows)
    P = plan(gid, train_rows, test_rows, seed, V, min_cal, cap)
    make = make or makers(tau, seed)
    err, logs, tuned = {}, [], {}
    for f in P["folds"]:
        t0 = time.time()
        sc, info = fit_fold_heads(y, X, gid, f["fit_groups"], tau, sizes, np.random.default_rng([int(seed), f["v"], 1]),
                                  static=True, cap=cap, heads=heads, backbone=backbone)
        score_scorers(sc, f, y[test_rows], test_rows, tau, err)
        info.update(fold=f["v"], heads_seconds=time.time() - t0, models={})
        for name in models:
            t1 = time.time()
            if name == "Emb-MLP" and name not in tuned:             # as run_blackbox.py --tune, on the first fold
                kw, tlog = bb.tune(make[name], bb.TUNE_GRID[name], X, y, gid, f["fit_groups"], tau,
                                   np.random.default_rng([int(seed), 4242]))
                tuned[name] = kw
                info["tune_log"] = [[float(loss), k] for loss, k in tlog]
            try:
                d = score_refit(name, make[name], tuned.get(name, {}), y, X, gid, P, f, test_rows, tau, err)
            except Exception as exc:                                   # the other methods go on; this one has NaN
                d = dict(error=f"{type(exc).__name__}: {exc}")
                e_all = err.setdefault(name, np.full(test_rows.size, np.nan))
                e_all[f["rows_v"]] = np.nan
            info["models"][name] = dict(d, seconds=time.time() - t1)
        logs.append(info)
    return dict(methods=metrics(err, y, qtrue, test_rows, P["test_m"], tau), folds=logs, tuned=tuned)


def one(task):
    """run_sim.one for the add-on: the same simulated data, the heads and models of OPT."""
    design, tau, rep, cfg = task
    opt = options()
    seed = run_sim.seed_of(design, tau, rep)
    if not run_sim.claim(cfg, design, tau, rep):
        return dict(design=design, tau=tau, rep=rep, seed=seed, skipped=True)
    t0 = time.time()
    try:
        d = simulate(design, tau, G=cfg["G"], ntest=cfg["ntest"], seed=seed)
        train, test = np.where(~d["is_test"])[0], np.where(d["is_test"])[0]
        res = evaluate(d["y"], d["X"], d["gid"], train, test, tau, seed, d["q"], V=cfg["V"], min_cal=cfg["min_cal"],
                       heads=tuple(opt["heads"]), models=tuple(opt["models"]), backbone=opt["backbone"])
        methods = {nm: dict(excess=100 * r["loss"], cov=r["cov"], cal_error=r["cal_error"], cov_by=r["cov_by"],
                            excess_by={k: 100 * v for k, v in r["loss_by"].items()}, n_test=r["n_test"])
                   for nm, r in res["methods"].items()}
        return dict(design=design, tau=tau, rep=rep, seed=seed, G=cfg["G"], methods=methods,
                    addon="heads" if opt["backbone"] == "B" else "heads_gb", backbone=opt["backbone"],
                    heads=list(opt["heads"]), models=list(opt["models"]), tuned=res["tuned"], folds=res["folds"],
                    secs=time.time() - t0)
    except Exception as exc:                                    # keep the batch alive; the error is recorded
        import traceback
        return dict(design=design, tau=tau, rep=rep, seed=seed, error=f"{type(exc).__name__}: {exc}",
                    trace=traceback.format_exc(), secs=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--backbone", choices=("B", "GB"), default="B")
    ap.add_argument("--heads", nargs="*", choices=HEADS_GB, default=None,
                    help="default: AURORA DSET NPMLE on B, every head of HEADS_GB on GB")
    ap.add_argument("--models", nargs="*", choices=MODELS, default=None, help="default: both on B, none on GB")
    a, rest = ap.parse_known_args()
    heads = a.heads if a.heads is not None else (HEADS if a.backbone == "B" else HEADS_GB)
    models = a.models if a.models is not None else (MODELS if a.backbone == "B" else ())
    OPT.update(heads=tuple(heads), models=tuple(models), backbone=a.backbone)
    os.environ[ENV] = json.dumps(dict(heads=list(heads), models=list(models), backbone=a.backbone))
    if "--out" not in rest:
        rest += ["--out", "results/sim_heads/sim_heads.jsonl"]
    sys.argv = [sys.argv[0]] + rest
    run_sim.one = one                     # run_sim.main looks `one` up when it runs: the add-on replaces it
    run_sim.main()


if __name__ == "__main__":
    main()
