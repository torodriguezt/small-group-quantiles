"""Does letting TEB's own LOO criterion choose a mean stage close the gap to the Gaussian baselines?

TEB-ms: a Gaussian LMM for the mean is fitted first; its shrunken group mean o_g enters as an offset and
TEB is applied to y - o_g. In the LOO criterion the offset is recomputed WITHOUT the left-out observation
for the whole group (o_{g,-i}), so no response of the left-out row enters its own prediction.
TEB-sel: chooses between TEB and TEB-ms by the LOO criterion (one more discrete member of the family).
Compared, on the same simulated data, with enc+mondrian and lmm-q+mondrian.
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/home/claude/teb_v04/code")
from bench_sim import evaluate, simulate
from teb.core import (C_GRID, Groups, check_loss, fit_eb, group_stat, loo_matrix, posterior,
                      select_c_delta)
from teb.baselines import (apply_mondrian, cv_shift_tables, encoded_fit, encoded_predict, lmm_fit,
                           lmm_group_posterior, lmm_predict_quantile)


def meanstage_offsets(y, X, gid, train, lf):
    """Full-group shrunken mean o_g and, per training row, the group's shrunken mean without that row."""
    r = y - X @ lf["beta"]
    g = gid[train]
    uniq, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    S = np.bincount(inv, weights=r[train], minlength=uniq.size)
    gam = lf["gamma"]
    o_full = n * gam / (1 + n * gam) * S / n
    m = n[inv] - 1
    o_loo = np.where(m > 0, m * gam / (1 + m * gam) * (S[inv] - r[train]) / np.maximum(m, 1), 0.0)
    return dict(zip(uniq.tolist(), o_full.tolist())), dict(zip(train.tolist(), o_loo.tolist()))


def teb_meanstage(y, X, gid, train, test, tau):
    lf = lmm_fit(y, X, gid, train)
    o_full, o_loo = meanstage_offsets(y, X, gid, train, lf)
    off = np.zeros(y.size)
    off[train] = [o_full[g] for g in gid[train].tolist()]
    groups = Groups(gid, train)
    eb = fit_eb(y - off, X, groups, tau)
    r0 = y - X @ eb["beta"]                       # residual before the offset
    sig, s2 = eb["sigma"], eb["s2"]
    best = None
    for c in C_GRID:
        E = []
        for n, bk in groups.buckets.items():
            if n < 2:
                continue
            idx = bk["idx"]
            oi = np.array([o_loo[i] for i in idx.ravel().tolist()]).reshape(idx.shape)  # o_{g,-i}
            Rl = loo_matrix(r0[idx]) - oi.reshape(-1, 1)          # others' residuals, offset without i
            M = posterior(Rl, tau, c * sig, s2)["M"].reshape(idx.shape)
            E.append((r0[idx] - oi - M).ravel())
        e = np.concatenate(E)
        d = np.quantile(e, tau)
        risk = np.mean(check_loss(e - d, tau))
        if best is None or risk < best[0]:
            best = (risk, c, d)
    risk, c, d = best
    rr = r0 - off
    Mg = group_stat(rr, groups, tau, c * sig, s2, "mean")
    pred = X[test] @ eb["beta"] + d + np.array([o_full.get(g, 0.0) + Mg.get(g, 0.0) for g in gid[test].tolist()])
    return pred, risk, c


def run(design, tau, seed):
    d = simulate(design, tau, seed=seed)
    y, X, gid = d["y"], d["X"], d["gid"]
    train, test = np.where(~d["is_test"])[0], np.where(d["is_test"])[0]
    groups = Groups(gid, train)
    tsize = np.array([groups.size.get(g, 0) for g in gid[test].tolist()])
    out = {}
    eb = fit_eb(y, X, groups, tau)
    r = y - X @ eb["beta"]
    sel = select_c_delta(r, groups, tau, eb["sigma"], eb["s2"])
    Mg = group_stat(r, groups, tau, sel["c"] * eb["sigma"], eb["s2"], "mean")
    p_teb = X[test] @ eb["beta"] + sel["delta"] + np.array([Mg.get(g, 0.0) for g in gid[test].tolist()])
    out["TEB"] = evaluate(p_teb, d, tau)
    p_ms, risk_ms, c_ms = teb_meanstage(y, X, gid, train, test, tau)
    out["TEB-ms"] = evaluate(p_ms, d, tau)
    use_ms = risk_ms < sel["risk"]
    out["TEB-sel"] = out["TEB-ms"] if use_ms else out["TEB"]

    def enc_fp(fit_rows, pred_rows):
        ef = encoded_fit(y, X, gid, fit_rows, tau)
        return encoded_predict(X[pred_rows], gid[pred_rows], ef)

    ef = encoded_fit(y, X, gid, train, tau)
    tab = cv_shift_tables(enc_fp, y, gid, train, tau, seed=seed)
    out["enc+mondrian"] = evaluate(apply_mondrian(encoded_predict(X[test], gid[test], ef), tsize, tab), d, tau)

    def lmm_fp(fit_rows, pred_rows):
        lf = lmm_fit(y, X, gid, fit_rows)
        b, v = lmm_group_posterior(y, X, gid, lf, fit_rows)
        return lmm_predict_quantile(X[pred_rows], gid[pred_rows], lf, b, v, tau)

    tab = cv_shift_tables(lmm_fp, y, gid, train, tau, seed=seed)
    out["lmm-q+mondrian"] = evaluate(apply_mondrian(lmm_fp(train, test), tsize, tab), d, tau)
    return out, dict(use_ms=bool(use_ms), c_ms=c_ms, c_teb=sel["c"])


if __name__ == "__main__":
    design = sys.argv[1]
    taus = [float(t) for t in sys.argv[2].split(",")]
    reps = int(sys.argv[3])
    res = []
    for tau in taus:
        for rep in range(reps):
            seed = 50000 + 1000 * rep + int(100 * tau) + 7919 * ["normal", "skewed_het", "group_scale", "t3"].index(design)
            t0 = time.time()
            out, info = run(design, tau, seed)
            res.append(dict(design=design, tau=tau, rep=rep, seed=seed, out=out, info=info))
            print(f"{design:12s} tau={tau:<5} rep={rep} ({time.time() - t0:4.1f}s) use_ms={info['use_ms']} | "
                  + " ".join(f"{k}={v[0]:.2f}" for k, v in out.items()), flush=True)
            json.dump(res, open(f"results/meanstage_{design}.json", "w"))
