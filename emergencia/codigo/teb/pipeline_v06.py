"""Methods of v0.6 on top of the pipeline of v0.5, without changing it.

`fit_fold_v06` calls teb.pipeline.fit_fold, keeps every scorer it returns and adds

  FAM1_A   one rule for all support sizes (teb.family_one) on backbone A: residuals of the exact EB fit at level tau
  FAM1_B   the same on backbone B: support on the mixed-model residuals, query scored with the two-step fixed part
  FAM1     the backbone with the smaller training criterion, chosen ONCE per level (not per size class)
  FAM1_P   ablation (path "pc" only): the three-parameter family with c = 0 (one shape for all sizes), on the
           backbone of FAM1
  FAM1_C   ablation: the family with p = tau (one prior center for all sizes), same backbone
  FAM1_PC  ablation (path "p", the default since 3 Dec 2026): the four-parameter family p_m = p + c / m
  TRULE    conjugate location-scale ("t") rule, one vector of constants for all sizes, backbone B
  GBM_OS   LightGBM quantile regression on the order statistics of the support, one model per size, backbone B
  TREE     tree backbone alone: LightGBM regression of y on the covariates WITHOUT the group, cross-fitted by
           groups and nested inside the fit folds, plus an offset (no group information)
  MEAN_T   shrunken mean (one variance ratio, trained) as a head on the residuals of the tree backbone
  FAM1_T   the trained family as a head on the residuals of the tree backbone
  TREEQ, MEAN_TQ, FAM1_TQ   the same three with LightGBM at level tau (quantile objective) as the backbone
  MLP0, MEAN_N, FAM1_N      the same three with an MLP at level tau as the backbone: the body of the embedding
                            network of teb.blackbox without the embedding (teb.backbones)
  FAM1_BB  the family on the backbone with the smallest training criterion among all the fitted ones (A, B and
           the group-free ones), chosen ONCE per level
  FAMK_F, FAMK_Z   the family with one temperature per support row (teb.family_kernel) on the backbone of FAM1_BB:
           rows near the query count more. The distance is taken in the backbone's own prediction (F) or in an
           index covariate, for instance the time of a panel (Z). Only in the m-shot harnesses (static=False)
  FAMK     the one with the smallest training criterion among FAM1_BB, FAMK_F and FAMK_Z

In the tables of v0.6 the method called FAM is FAM1, and the FAM of v0.5 (one rule per size class, backbone chosen
per class) is the ablation "FAM-size".

Options are read from the environment so that worker processes see them:
  TEB_V06_PATH   "p", "c" or "pc": how the shape depends on the support size (default: teb.family_one.DEFAULT_PATH)
  TEB_V06_TREE   "0" to skip the tree backbone
  TEB_V06_BACKBONES  comma-separated group-free backbones: T (trees), TQ (trees at level tau), N (MLP at level
                 tau). Default "T"
  TEB_V06_RULES  "0" to skip TRULE and GBM_OS
  TEB_V06_ABLATE "0" to skip the ablations (FAM1_P or FAM1_PC, and FAM1_C)
  TEB_V06_TREE_THREADS  threads of each backbone fit (default 1)
  TEB_V06_KERNEL    comma-separated indices of the kernel heads: F (backbone prediction), Z (index covariate).
                    Default: none
  TEB_V06_INDEX_COL column of X with the index covariate of Z (0 is the intercept)

Status: written on 29 Nov 2026; smoke-tested on synthetic data with experiments/smoke_v06.py. To use it, run
experiments/run_real_v06.py or experiments/run_sim_v06.py, which replace teb.mshot.fit_fold by this function.
"""
from __future__ import annotations

import os

import numpy as np

from .episodes import episode_index, forecast_time
from .family_one import DEFAULT_PATH, teb_start_one, train_linear, train_one
from .pipeline import Scorer, fit_fold


# group-free backbones: tag -> (kind of teb.backbones, name of the backbone alone, suffix of its heads)
BACKBONES = {"T": ("tree", "TREE", "T"), "TQ": ("treeq", "TREEQ", "TQ"), "N": ("mlp", "MLP0", "N")}


def _options():
    tags = [t.strip().upper() for t in os.environ.get("TEB_V06_BACKBONES", "T").split(",") if t.strip()]
    if os.environ.get("TEB_V06_TREE", "1") == "0":
        tags = [t for t in tags if t != "T"]
    unknown = [t for t in tags if t not in BACKBONES]
    if unknown:
        raise ValueError(f"TEB_V06_BACKBONES: unknown backbone(s) {unknown}; use {sorted(BACKBONES)}")
    kern = [t.strip().upper() for t in os.environ.get("TEB_V06_KERNEL", "").split(",") if t.strip()]
    if [t for t in kern if t not in ("F", "Z")]:
        raise ValueError(f"TEB_V06_KERNEL: use F and/or Z, got {kern}")
    col = os.environ.get("TEB_V06_INDEX_COL")
    if "Z" in kern and col is None:
        raise ValueError("TEB_V06_KERNEL has Z but TEB_V06_INDEX_COL is not set")
    return dict(path=os.environ.get("TEB_V06_PATH", DEFAULT_PATH), backbones=tags,
                rules=os.environ.get("TEB_V06_RULES", "1") != "0", ablate=os.environ.get("TEB_V06_ABLATE", "1") != "0",
                threads=int(os.environ.get("TEB_V06_TREE_THREADS", "1")), kernel=kern,
                index_col=None if col is None else int(col))


class KScorer(Scorer):
    """A scorer whose summary also depends on the query row (the kernel weights use its index covariate).
    `summ` is not defined for it, so the static harness of the simulation cannot use it."""

    def __init__(self, name, qres, summ_q):
        def no_summary(S):
            raise NotImplementedError(f"{name}: the summary depends on the query; use score(S, q)")

        super().__init__(name, qres, no_summary)
        self.summ_q = summ_q

    def score(self, S_idx, q_idx):
        S_idx, q_idx = np.asarray(S_idx), np.asarray(q_idx)
        return self.qres(S_idx.shape[1])[q_idx] - self.summ_q(S_idx, q_idx)


def _posterior_start(rule, ep_res, tau, scale):
    """(p, c, log s, log kappa) to start the kernel search from: the trained member, or, when the linear branch
    was chosen, the member with the largest s of the box and the best log kappa of a grid."""
    if rule.kind == "posterior":
        from .family_kernel import start_from
        return start_from(rule.theta, rule.path, tau)
    from .family import GRID_LK, loo_loss
    from .family_kernel import rule_kernel

    def crit(lk):
        th = (float(tau), 0.0, 3.5, lk, 6.0, 1.0)
        return float(np.mean([loo_loss(q - rule_kernel(S, np.zeros_like(S), th, scale), tau)[0] for S, q in ep_res.values()]))

    return (float(tau), 0.0, 3.5, float(min(GRID_LK, key=crit)))


def tree_backbone(y, X, gid, fit_rows, rng, threads=1, inner=3):
    """Out-of-sample fitted values of a LightGBM regression on the covariates (teb.backbones, kind "tree")."""
    from .backbones import crossfit_backbone
    return crossfit_backbone("tree", y, X, gid, fit_rows, None, rng, threads=threads, inner=inner)


def fit_fold_v06(y, X, gid, fit_groups, tau, sizes, rng, static=False, use_eb=True, extras=False, cap=30,
                 max_per_m=3000, maxit_eb=400):
    """Same signature and return value as teb.pipeline.fit_fold; adds the scorers listed in the module docstring."""
    opt = _options()
    sc, info = fit_fold(y, X, gid, fit_groups, tau, sizes, rng, static=static, use_eb=use_eb, extras=extras, cap=cap,
                        max_per_m=max_per_m, maxit_eb=maxit_eb)
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    gid = np.asarray(gid)
    groups = [np.asarray(r) for r in fit_groups if len(r) > 0]
    fit_rows = np.concatenate(groups)
    sizes = tuple(int(m) for m in sizes)
    rl = sc["BLUP"].qres(1)                                          # residuals of the Gaussian mixed model
    r2 = sc["2STEP"].qres(1)                                         # residuals of the two-step fixed part
    ra = sc["OS"].qres(1) if "OS" in sc else None                    # residuals of the exact EB fit at level tau
    ep = episode_index([r for r in groups if r.size >= 2], rng, small_m=sizes, loo_other=static, cap=cap,
                       max_per_m=max_per_m, time=forecast_time(X))
    v06 = dict(path=opt["path"], episodes={int(m): int(q.size) for m, (S, q) in ep.items()})

    # ---- one rule for all sizes on the two linear backbones
    scale_l = float(np.std(rl[fit_rows]))
    one_b = train_one({m: (rl[S], r2[q]) for m, (S, q) in ep.items()}, tau, scale_l, path=opt["path"], rng=rng)
    sc["FAM1_B"] = Scorer("FAM1_B", lambda m: r2, lambda S: one_b.predict(rl[S]))
    v06["fam1_b"] = one_b.describe()
    pick = "B"
    bank = {"B": dict(sup=rl, qry=r2, scale=scale_l, rule=one_b)}     # residuals and trained rule of each backbone
    if ra is not None:
        scale_a = float(np.std(ra[fit_rows]))
        st = [teb_start_one(scale_a if scale_a > 0 else 1.0, info["sigma"], info["s2"], tau, opt["path"], info["c_teb"])]
        one_a = train_one({m: (ra[S], ra[q]) for m, (S, q) in ep.items()}, tau, scale_a, path=opt["path"], starts=st, rng=rng)
        sc["FAM1_A"] = Scorer("FAM1_A", lambda m: ra, lambda S: one_a.predict(ra[S]))
        v06["fam1_a"] = one_a.describe()
        pick = "A" if one_a.criterion <= one_b.criterion else "B"
        bank["A"] = dict(sup=ra, qry=ra, scale=scale_a, rule=one_a)
    if pick == "A":
        sc["FAM1"] = Scorer("FAM1", lambda m: ra, lambda S: one_a.predict(ra[S]))
    else:
        sc["FAM1"] = Scorer("FAM1", lambda m: r2, lambda S: one_b.predict(rl[S]))
    v06["pick1"] = pick
    variants = {"pc": (("FAM1_P", "p"), ("FAM1_C", "c")), "p": (("FAM1_PC", "pc"), ("FAM1_C", "c"))}
    if opt["ablate"] and opt["path"] in variants:
        if pick == "A":
            res_s, res_q, scale_x = ra, ra, scale_a
        else:
            res_s, res_q, scale_x = rl, r2, scale_l
        for tag, pth in variants[opt["path"]]:
            rule = train_one({m: (res_s[S], res_q[q]) for m, (S, q) in ep.items()}, tau, scale_x, path=pth, rng=rng)
            sc[tag] = Scorer(tag, lambda m, a=res_q: a, lambda S, r=rule, a=res_s: r.predict(a[S]))
            v06[tag.lower()] = rule.describe()

    # ---- competitors on the residuals of backbone B
    if opt["rules"]:
        from .rules_extra import train_gbm, train_t
        tr = train_t({m: (rl[S], r2[q]) for m, (S, q) in ep.items()}, tau, scale_l, rng=rng)
        sc["TRULE"] = Scorer("TRULE", lambda m: r2, lambda S: tr.predict(rl[S]))
        v06["trule"] = tr.describe()
        try:
            gb = train_gbm({m: (rl[S], r2[q]) for m, (S, q) in ep.items() if m in sizes}, tau,
                           groups={m: gid[q] for m, (S, q) in ep.items()}, rng=rng)

            def gbm_summ(S):
                S = np.asarray(S)
                return gb.predict(rl[S]) if S.shape[1] in gb.models else np.zeros(S.shape[0])

            sc["GBM_OS"] = Scorer("GBM_OS", lambda m: r2, gbm_summ)
            v06["gbm_sizes"] = sorted(int(m) for m in gb.models)
        except ImportError as exc:
            v06["gbm_error"] = repr(exc)

    # ---- group-free backbones, alone and with two heads
    crit = {}                                                        # training criterion of the family per backbone
    if "FAM1_A" in sc:
        crit["A"] = float(one_a.criterion)
    crit["B"] = float(one_b.criterion)
    for tag in opt["backbones"]:
        kind, alone, suf = BACKBONES[tag]
        try:
            from .backbones import crossfit_backbone
            rt = y - crossfit_backbone(kind, y, X, gid, fit_rows, tau, rng, threads=opt["threads"])
        except ImportError as exc:
            v06[f"backbone_{tag}_error"] = repr(exc)
            continue
        scale_t = float(np.std(rt[fit_rows]))
        ept = {m: (rt[S], rt[q]) for m, (S, q) in ep.items()}
        one_t = train_one(ept, tau, scale_t, path=opt["path"], rng=rng)
        lin_t = train_linear(ept, tau, rng=rng)
        off = float(np.quantile(rt[fit_rows], tau))
        sc[alone] = Scorer(alone, lambda m, a=rt: a, lambda S, o=off: np.full(np.asarray(S).shape[0], o))
        sc[f"MEAN_{suf}"] = Scorer(f"MEAN_{suf}", lambda m, a=rt: a, lambda S, r=lin_t, a=rt: r.predict(a[S]))
        sc[f"FAM1_{suf}"] = Scorer(f"FAM1_{suf}", lambda m, a=rt: a, lambda S, r=one_t, a=rt: r.predict(a[S]))
        crit[tag] = float(one_t.criterion)
        bank[tag] = dict(sup=rt, qry=rt, scale=scale_t, rule=one_t)
        v06[f"fam1_{suf.lower()}"] = one_t.describe()
        v06[f"mean_{suf.lower()}"] = lin_t.describe()
        v06[f"resid_sd_{suf.lower()}"] = scale_t
    v06["linear_resid_sd"] = scale_l
    v06["criterion_by_backbone"] = crit
    best = min(crit, key=crit.get)
    src = {"A": "FAM1_A", "B": "FAM1_B"}
    src.update({tag: f"FAM1_{BACKBONES[tag][2]}" for tag in BACKBONES})
    chosen = sc[src[best]]
    sc["FAM1_BB"] = Scorer("FAM1_BB", chosen.qres, chosen.summ)
    v06["pick_bb"] = best

    # ---- kernel heads on the chosen backbone: one temperature per support row
    if opt["kernel"] and not static:
        from .family_kernel import train_kernel
        bk = bank[best]
        sup, qry, scale_k = bk["sup"], bk["qry"], bk["scale"]
        ep_res = {m: (sup[S], qry[q]) for m, (S, q) in ep.items()}
        start = _posterior_start(bk["rule"], ep_res, tau, scale_k)
        crit_k = {"FAM1_BB": crit[best]}
        for idx in opt["kernel"]:
            if idx == "F":
                zz = y - qry                                          # the backbone's prediction
            else:
                zz = X[:, opt["index_col"]]
            zz = zz / (float(np.std(zz[fit_rows])) or 1.0)
            ker = train_kernel({m: (sup[S], qry[q], np.abs(zz[S] - zz[q][:, None])) for m, (S, q) in ep.items()},
                               tau, scale_k, start, rng=rng, free_center=opt["path"] == "pc")
            nm = f"FAMK_{idx}"
            sc[nm] = KScorer(nm, lambda m, a=qry: a,
                             lambda S, q, r=ker, a=sup, z=zz: r.predict(a[S], np.abs(z[S] - z[q][:, None])))
            crit_k[nm] = float(ker.criterion)
            v06[nm.lower()] = ker.describe()
        best_k = min(crit_k, key=crit_k.get)
        src_k = sc[best_k]
        sc["FAMK"] = KScorer("FAMK", src_k.qres, src_k.summ_q) if isinstance(src_k, KScorer) \
            else Scorer("FAMK", src_k.qres, src_k.summ)
        v06["criterion_kernel"] = crit_k
        v06["pick_k"] = best_k
    info["v06"] = v06
    return sc, info
