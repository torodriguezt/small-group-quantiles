"""Two competitors added after the main runs, scored on the same episodes without repeating those runs.

  LQMM         the predictor of the R package lqmm: best linear predictor of the group effect under asymmetric
               Laplace errors, at the scales of the exact marginal likelihood (teb.rules_extra.blp_ald). Closed form.
  GPBtree-FL   GPBoost with boosted trees for the fixed part and a random intercept for the group
               (teb.blackbox.GPBoostTrees). It is refitted with the supports, like the other black boxes.

The episodes of the main runs depend only on the seed, the fold and the repetition, so a run with other methods
draws the same ones. Here every fold fits only what these two need (pooled quantile regression, Gaussian mixed
model, exact EB fit), which is a small part of the cost of the main runs.

  python experiments/run_addon.py real --data data/wages.npz --workers 8
        closed-form protocol (as run_real_v06.py): LQMM, plus pooled, BLUP, OS, MODE_EB and EB as controls.
        Writes results/real_addon.
  python experiments/run_addon.py blackbox --data data/wages.npz --workers 8 --tune
        episodes of the black-box table (as run_blackbox_v06.py): GPBtree-FL and LQMM, plus pooled and BLUP as
        controls. Writes results/blackbox_addon.

The remaining options are those of run_real.py and run_blackbox.py (--taus, --seeds, --smoke, ...); use the same
ones as in the main runs. Then experiments/merge_addon.py adds the new columns to copies of the main results,
after checking with the controls that the episodes and the fits are the same.

Status: the closed-form stage was executed on 1 Dec 2026 on Wages (see docs/BITACORA.md); the black-box stage was
executed in smoke mode only.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

import run_blackbox  # noqa: E402  (sets the thread variables)
import run_real  # noqa: E402
import teb.mshot  # noqa: E402
from teb.baselines import lmm_fit, qr_smooth  # noqa: E402
from teb.core import Groups, fit_eb  # noqa: E402
from teb.family import post_mean, post_mode  # noqa: E402
from teb.pipeline import Scorer  # noqa: E402
from teb.rules_extra import add_lqmm  # noqa: E402


def fit_fold_lite(y, X, gid, fit_groups, tau, sizes, rng, static=False, use_eb=True, extras=False, cap=30,
                  max_per_m=3000, maxit_eb=400):
    """The part of teb.pipeline.fit_fold that the add-on needs, with the same calls, so that the scorers it shares
    with the main run (pooled, BLUP, OS, MODE_EB, EB) return the same numbers."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    gid = np.asarray(gid)
    fit_groups = [np.asarray(r) for r in fit_groups if len(r) > 0]
    fit_rows = np.concatenate(fit_groups)
    beta_q = qr_smooth(X[fit_rows], y[fit_rows], tau)
    rq = y - X @ beta_q
    lf = lmm_fit(y, X, gid, fit_rows)
    rl = y - X @ lf["beta"]
    gam = float(lf["gamma"])

    def shrink(m):
        return m * gam / (1.0 + m * gam)

    sc = {"pooled": Scorer("pooled", lambda m: rq, lambda S: np.zeros(np.asarray(S).shape[0])),
          "BLUP": Scorer("BLUP", lambda m: rl, lambda S: shrink(S.shape[1]) * rl[S].mean(axis=1))}
    groups = Groups(gid, fit_rows)
    eb = fit_eb(y, X, groups, tau, beta0=beta_q, maxiter=maxit_eb)
    ra = y - X @ eb["beta"]
    sig, s2 = float(eb["sigma"]), float(eb["s2"])

    def os_summ(S):
        m = S.shape[1]
        k = min(max(int(np.ceil(tau * m)), 1), m)
        return np.sort(ra[S], axis=1)[:, k - 1]

    sc["OS"] = Scorer("OS", lambda m: ra, os_summ)
    sc["MODE_EB"] = Scorer("MODE_EB", lambda m: ra, lambda S: post_mode(ra[S], tau, sig, s2))
    sc["EB"] = Scorer("EB", lambda m: ra, lambda S: post_mean(ra[S], tau, sig, s2))
    info = dict(tau=float(tau), n_fit_rows=int(fit_rows.size), n_fit_groups=len(fit_groups), gamma=gam, sigma=sig,
                s2=s2, eb_converged=bool(eb["converged"]), addon=True)
    return add_lqmm(sc, info, tau), info


# at import time, so that worker processes started with "spawn" use them as well
teb.mshot.fit_fold = fit_fold_lite
run_blackbox.fit_fold = fit_fold_lite
run_blackbox.CLOSED = ("pooled", "BLUP", "LQMM")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("real", "blackbox"):
        raise SystemExit(__doc__)
    stage, rest = sys.argv[1], sys.argv[2:]
    if "--out" not in rest:
        rest += ["--out", f"results/{stage}_addon"]
    if stage == "real":
        if "--no-extras" not in rest:
            rest.append("--no-extras")
        sys.argv = [sys.argv[0]] + rest
        run_real.main()
    else:
        if "--models" not in rest:
            rest += ["--models", "gpboost_trees"]
        sys.argv = [sys.argv[0]] + rest
        run_blackbox.main()
