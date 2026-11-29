"""Benchmark of TEB := (c, delta) against the new baselines on the design of Section 4.1.

Methods (test predictions):
  pooled            linear QR ignoring groups
  mode / +shift / +mondrian       exact posterior mode at the EB estimate (= GPBoost-FL predictor with
                                  exact marginal), raw, with CV global shift, with CV Mondrian shift
  mode-LOO          mode with (weight decay, offset) tuned by LOO: additive group embedding + pinball +
                    weight decay, tuned for prediction (Prop. A.4)
  enc / +shift / +mondrian        two-step encoded QR (Gaussian LMM + LOO shrunken group mean)
  lmm-q / +mondrian               Gaussian LMM posterior predictive quantile
  EB+delta          exact posterior mean at EB scale + LOO offset
  TEB               exact posterior mean, (c, delta) by LOO            <- the method
  TEB+size-delta    TEB's c, one LOO offset per group-size bin (fair counterpart of Mondrian)
  c*-HW             c = tau(1-tau)/(sigma f_hat) (information matching) + LOO offset
  SafeBayes         c from R-SafeBayes (eta <= 1) + LOO offset
Metrics: excess pinball loss x100 (vs true conditional quantile) and size-conditional calibration error
  sum_n P(n) |coverage_n - tau|.
"""
import json
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, "/home/claude/teb_v04/code")
from teb.core import (C_GRID, Groups, bin_of, binned_quantiles, check_loss, cstar_information_matching,
                      fit_eb, group_stat, loo_residuals, safebayes_c, select_c_delta)
from teb.baselines import (apply_mondrian, cv_shift_tables, encoded_fit, encoded_predict, lmm_fit,
                           lmm_group_posterior, lmm_predict_quantile, qr_fit)

SIZES = np.array([1, 2, 3, 5, 10, 30])
PROBS = np.array([0.15, 0.25, 0.20, 0.20, 0.12, 0.08])


def err_quantile(design, tau):
    if design in ("normal", "group_scale"):
        return stats.norm.ppf(tau)
    if design == "skewed_het":
        return (stats.gamma.ppf(tau, 2) - 2) / np.sqrt(2)
    if design == "t3":
        return stats.t.ppf(tau, 3) / np.sqrt(3)


def draw_err(design, rng, size):
    if design in ("normal", "group_scale"):
        return rng.standard_normal(size)
    if design == "skewed_het":
        return (rng.gamma(2.0, 1.0, size) - 2) / np.sqrt(2)
    if design == "t3":
        return rng.standard_t(3, size) / np.sqrt(3)


def simulate(design, tau, G=2000, ntest=20, seed=0):
    rng = np.random.default_rng(seed)
    n_g = rng.choice(SIZES, size=G, p=PROBS)
    v = rng.standard_normal(G)
    w = rng.normal(0, 0.5, G)
    gid = np.repeat(np.arange(G), n_g + ntest)
    is_test = np.concatenate([np.r_[np.zeros(n), np.ones(ntest)] for n in n_g]).astype(bool)
    x = rng.uniform(0, 2, gid.size)
    e = draw_err(design, rng, gid.size)
    if design == "skewed_het":
        sc = 1 + x / 2
    elif design == "group_scale":
        sc = np.exp(w)[gid]
    else:
        sc = np.ones(gid.size)
    y = 1 + 2 * x + v[gid] + sc * e
    q = 1 + 2 * x + v[gid] + sc * err_quantile(design, tau)
    X = np.column_stack([np.ones(gid.size), x])
    return dict(y=y, X=X, gid=gid, is_test=is_test, q=q, n_g=n_g)


def evaluate(pred, d, tau):
    t = d["is_test"]
    y, q = d["y"][t], d["q"][t]
    ex = np.mean(check_loss(y - pred, tau) - check_loss(y - q, tau))
    size = d["n_g"][d["gid"][t]]
    cal = 0.0
    for n, p in zip(SIZES, PROBS):
        sel = size == n
        if sel.any():
            cal += p * abs(np.mean(y[sel] <= pred[sel]) - tau)
    return 100 * ex, cal


def run_one(design, tau, seed, G=2000):
    d = simulate(design, tau, G=G, seed=seed)
    y, X, gid = d["y"], d["X"], d["gid"]
    train = np.where(~d["is_test"])[0]
    test = np.where(d["is_test"])[0]
    groups = Groups(gid, train)
    tsize = np.array([groups.size.get(g, 0) for g in gid[test].tolist()])
    out = {}
    T = {}

    t0 = time.time()
    out["pooled"] = evaluate(X[test] @ qr_fit(X[train], y[train], tau), d, tau)

    eb = fit_eb(y, X, groups, tau)
    T["eb_fit"] = time.time() - t0
    r = y - X @ eb["beta"]
    sig, s2 = eb["sigma"], eb["s2"]

    def mode_fp(fit_rows, pred_rows):
        gr = Groups(gid, fit_rows)
        f = fit_eb(y, X, gr, tau, beta0=eb["beta"], sigma0=sig, s20=s2)
        md = group_stat(y - X @ f["beta"], gr, tau, f["sigma"], f["s2"], "mode")
        return X[pred_rows] @ f["beta"] + np.array([md.get(g, 0.0) for g in gid[pred_rows].tolist()])

    md = group_stat(r, groups, tau, sig, s2, "mode")
    p_mode = X[test] @ eb["beta"] + np.array([md.get(g, 0.0) for g in gid[test].tolist()])
    tab = cv_shift_tables(mode_fp, y, gid, train, tau, seed=seed)
    out["mode"] = evaluate(p_mode, d, tau)
    out["mode+shift"] = evaluate(p_mode + tab["global_shift"], d, tau)
    out["mode+mondrian"] = evaluate(apply_mondrian(p_mode, tsize, tab), d, tau)

    sm = select_c_delta(r, groups, tau, sig, s2, grid=2.0 ** (np.arange(-12, 21) / 2.0), stat="mode")
    md2 = group_stat(r, groups, tau, sm["c"] * sig, s2, "mode")
    out["mode-LOO"] = evaluate(X[test] @ eb["beta"] + sm["delta"] +
                               np.array([md2.get(g, 0.0) for g in gid[test].tolist()]), d, tau)

    def enc_fp(fit_rows, pred_rows):
        ef = encoded_fit(y, X, gid, fit_rows, tau)
        return encoded_predict(X[pred_rows], gid[pred_rows], ef)

    ef = encoded_fit(y, X, gid, train, tau)
    p_enc = encoded_predict(X[test], gid[test], ef)
    tab = cv_shift_tables(enc_fp, y, gid, train, tau, seed=seed)
    out["enc"] = evaluate(p_enc, d, tau)
    out["enc+shift"] = evaluate(p_enc + tab["global_shift"], d, tau)
    out["enc+mondrian"] = evaluate(apply_mondrian(p_enc, tsize, tab), d, tau)

    def lmm_fp(fit_rows, pred_rows):
        lf = lmm_fit(y, X, gid, fit_rows)
        b, v = lmm_group_posterior(y, X, gid, lf, fit_rows)
        return lmm_predict_quantile(X[pred_rows], gid[pred_rows], lf, b, v, tau)

    p_lmm = lmm_fp(train, test)
    tab = cv_shift_tables(lmm_fp, y, gid, train, tau, seed=seed)
    out["lmm-q"] = evaluate(p_lmm, d, tau)
    out["lmm-q+mondrian"] = evaluate(apply_mondrian(p_lmm, tsize, tab), d, tau)

    def mean_pred(c, delta=0.0, delta_rows=None):
        Mg = group_stat(r, groups, tau, c * sig, s2, "mean")
        base = X[test] @ eb["beta"] + np.array([Mg.get(g, 0.0) for g in gid[test].tolist()])
        return base + (delta if delta_rows is None else delta_rows)

    e1, _ = loo_residuals(r, groups, tau, sig, s2)
    out["EB+delta"] = evaluate(mean_pred(1.0, np.quantile(e1, tau)), d, tau)

    t0 = time.time()
    sel = select_c_delta(r, groups, tau, sig, s2)
    T["teb_select"] = time.time() - t0
    out["TEB"] = evaluate(mean_pred(sel["c"], sel["delta"]), d, tau)

    e, m = loo_residuals(r, groups, tau, sel["c"] * sig, s2)
    qb = binned_quantiles(e, m, tau, fallback=sel["delta"])
    drows = np.array([qb.get(int(j), sel["delta"]) for j in bin_of(tsize)])
    out["TEB+size-delta"] = evaluate(mean_pred(sel["c"], delta_rows=drows), d, tau)

    hw = cstar_information_matching(r, groups, tau, sig, s2)
    e, _ = loo_residuals(r, groups, tau, hw["c"] * sig, s2)
    out["c*-HW"] = evaluate(mean_pred(hw["c"], np.quantile(e, tau)), d, tau)

    t0 = time.time()
    sb = safebayes_c(r, groups, tau, sig, s2, n_perm=2, seed=seed)
    T["safebayes"] = time.time() - t0
    e, _ = loo_residuals(r, groups, tau, sb["c"] * sig, s2)
    out["SafeBayes"] = evaluate(mean_pred(sb["c"], np.quantile(e, tau)), d, tau)

    info = dict(c_teb=sel["c"], c_hw=hw["c"], c_sb=sb["c"], c_mode=sm["c"], sigma=sig, s2=s2,
                hw_nmin=hw["nmin"], times=T)
    return out, info


if __name__ == "__main__":
    designs = sys.argv[1].split(",")
    taus = [float(t) for t in sys.argv[2].split(",")]
    reps = int(sys.argv[3])
    outfile = sys.argv[4]
    results = []
    for design in designs:
        for tau in taus:
            for rep in range(reps):
                t0 = time.time()
                seed = 1000 * rep + int(100 * tau) + 7919 * ["normal", "skewed_het", "group_scale", "t3"].index(design)
                out, info = run_one(design, tau, seed=seed)
                info["seed"] = seed
                results.append(dict(design=design, tau=tau, rep=rep, out=out, info=info))
                print(f"{design:12s} tau={tau:<5} rep={rep} ({time.time() - t0:5.1f}s) "
                      f"c: TEB={info['c_teb']:.2f} HW={info['c_hw']:.2f} SB={info['c_sb']:.2f} | "
                      + " ".join(f"{k}={v[0]:.2f}" for k, v in out.items()), flush=True)
                with open(outfile, "w") as fh:
                    json.dump(results, fh)
