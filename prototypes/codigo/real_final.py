"""m-shot quantile prediction on real grouped data: which group summary is best once every method is calibrated?

Task (m-shot): for a group with at least m+1 rows, predict the tau-quantile of one row (query) from m other rows
(support) and the covariates. Folds of groups; everything global is fitted on the other folds. In the test fold
each group gives one random episode per repetition; the groups are split in two halves and the size offset of each
half is the conformal rank of the scores of the other half (exact m-shot coverage for every method).

Summaries compared (OS, MODE, TEB, gTEB use the fixed part of the exact EB fit with all covariates; BLUP that of the
Gaussian mixed model; 2STEP its own quantile regression):
  pooled   no group information
  OS       order statistic r_(ceil(tau m)) of the support ("locked" posterior mode)
  MODE     exact posterior mode, temperature by leave-one-out
  TEB      exact posterior mean, EB scales, one temperature by leave-one-out (the method of v0.4)
  BLUP     Gaussian mixed model: shrunken mean of level-free residuals
  2STEP    quantile regression of y on [x, leave-one-out shrunken group mean]
  gTEB     posterior-mean family with (b, s, kappa) trained per size class by leave-one-out pinball risk
  AGG      per-class quantile regression on [shrunken mean, TEB mean, L-scale]  (stacking)
  gTEB3    the same family with the support summarized on level-free (mixed-model) residuals and the query scored
           with the two-step fixed part (no EB fit)
  SEL      per size class, gTEB or gTEB3, whichever has the smaller leave-one-out loss on the fit folds

Run:  python -I real_bench.py <code dir> <data .npz | listings.csv.gz> <name> <tau> <out.json> [V] [R]
"""
import json
import sys
import time

import numpy as np

CODE, PATH, NAME, TAU, OUT = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
V = int(sys.argv[6]) if len(sys.argv) > 6 else 4
REPS = int(sys.argv[7]) if len(sys.argv) > 7 else 10
sys.path.insert(0, CODE)
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from teb.baselines import lmm_fit  # noqa: E402
from teb.core import C_GRID, Groups, fit_eb, loo_residuals  # noqa: E402
from teb.crossfit import select_c_sizeoffsets, size_class  # noqa: E402
import fslib  # noqa: E402
from fslib import check, conformal_offset, post_mean, post_mode, qr_smooth  # noqa: E402

MS = (1, 2, 3, 5, 10)
CAP = 30
METHODS = ("pooled", "OS", "MODE", "TEB", "BLUP", "2STEP", "gTEB", "AGG", "gTEB3", "SEL")


def load(path):
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=False)
        return d["y"].astype(float), d["X"].astype(float), d["gid"]
    import pandas as pd
    df = pd.read_csv(path, low_memory=False)
    price = pd.to_numeric(df["price"].astype(str).str.replace(r"[\$,]", "", regex=True), errors="coerce")
    df = df.assign(price_num=price)
    df = df[(df.price_num >= 10) & (df.price_num <= 10000)].copy()
    y = np.log(df.price_num.to_numpy())
    num = pd.DataFrame(index=df.index)
    num["log_acc"] = np.log(df.accommodates.clip(lower=1))
    for c in ["bedrooms", "beds", "bathrooms"]:
        v = pd.to_numeric(df[c], errors="coerce")
        num[c] = v.fillna(v.median())
        num[c + "_na"] = v.isna().astype(float)
    mn = df.minimum_nights.fillna(30)
    num["log_minn"] = np.log1p(mn)
    num["minn30"] = (mn >= 30).astype(float)
    num["log_rev"] = np.log1p(df.number_of_reviews.fillna(0))
    v = pd.to_numeric(df.review_scores_rating, errors="coerce")
    num["rating"] = v.fillna(v.mean())
    num["rating_na"] = v.isna().astype(float)
    num["avail"] = df.availability_365.fillna(0) / 365
    num["superhost"] = (df.host_is_superhost == "t").astype(float)
    num["lat"] = df.latitude
    num["lon"] = df.longitude
    dummies = pd.get_dummies(df[["room_type", "neighbourhood_group_cleansed"]].astype(str), drop_first=True, dtype=float)
    Xdf = pd.concat([num, dummies], axis=1)
    Xdf = Xdf.loc[:, Xdf.std(ddof=0) > 0]
    X = np.column_stack([np.ones(len(df)), ((Xdf - Xdf.mean()) / Xdf.std(ddof=0)).to_numpy()])
    return y, X, pd.factorize(df.host_id)[0]


def episode_index(groups_rows, rng, small_m=MS, max_per_m=3000):
    """dict m -> (support rows (E, m), query rows (E,)): one random (m+1)-subset per group, all its LOO episodes."""
    by_n = {}
    for rows in groups_rows:
        by_n.setdefault(len(rows), []).append(rows)
    out = {}
    for n, lst in by_n.items():
        I = np.stack(lst)
        for m in small_m:
            if n < m + 1:
                continue
            sub = I if n == m + 1 else np.take_along_axis(I, np.argsort(rng.random(I.shape), axis=1)[:, :m + 1], axis=1)
            keep = np.array([[j for j in range(m + 1) if j != i] for i in range(m + 1)])
            S, q = sub[:, keep].reshape(-1, m), sub.reshape(-1)
            out[m] = (np.concatenate([out[m][0], S]), np.concatenate([out[m][1], q])) if m in out else (S, q)
    for m, (S, q) in list(out.items()):
        if q.size > max_per_m:
            sel = rng.choice(q.size, max_per_m, replace=False)
            out[m] = (S[sel], q[sel])
    return out


def l_scale(R):
    """Sample L-scale (second L-moment) of each row; 0 for m = 1."""
    m = R.shape[1]
    if m < 2:
        return np.zeros(R.shape[0])
    Rs = np.sort(R, axis=1)
    return Rs @ (2 * np.arange(1, m + 1) - m - 1) / (m * (m - 1))


def main():
    t0 = time.time()
    y, X, gid = load(PATH)
    tau = TAU
    G = int(gid.max()) + 1
    order = np.argsort(gid, kind="stable")
    _, start, cnt = np.unique(gid[order], return_index=True, return_counts=True)
    rows_all = [order[s:s + c] for s, c in zip(start, cnt)]
    rng = np.random.default_rng(20261129)
    fold = rng.permutation(G) % V
    capped = [r if r.size <= CAP else rng.choice(r, CAP, replace=False) for r in rows_all]
    print(f"[{NAME}] tau={tau} rows={y.size} groups={G} p={X.shape[1]} V={V} reps={REPS}", flush=True)
    rec = {m: {k: [] for k in ("gid", "half", "smean") + METHODS} for m in MS}       # per-episode scores
    params = []
    for v in range(V):
        fit_groups = [capped[g] for g in range(G) if fold[g] != v]
        fit_rows = np.concatenate(fit_groups)
        beta_q = qr_smooth(X[fit_rows], y[fit_rows], tau)
        rq = y - X @ beta_q
        lf = lmm_fit(y, X, gid, fit_rows)
        rl = y - X @ lf["beta"]
        gam = lf["gamma"]
        shrink = lambda m: m * gam / (1 + m * gam)
        groups = Groups(gid, fit_rows)
        eb = fit_eb(y, X, groups, tau, beta0=beta_q, maxiter=400)
        ra = y - X @ eb["beta"]
        sig, s2 = eb["sigma"], eb["s2"]
        sel = select_c_sizeoffsets(ra, groups, tau, sig, s2, C_GRID, 5)
        c_teb = sel["c"]
        best = None                                             # mode: temperature by LOO with class offsets
        for c in 2.0 ** np.arange(-6, 11):
            e, mm = loo_residuals(ra, groups, tau, c * sig, s2, stat="mode")
            cls = size_class(mm, 5)
            tot = 0.0
            for k in np.unique(cls):
                ek = e[cls == k]
                tot += check(ek - np.quantile(ek, tau), tau).sum()
            if best is None or tot < best[0]:
                best = (tot, c)
        c_mode = best[1]
        scale = float(np.std(ra[fit_rows]))
        ep = episode_index([r for r in fit_groups if r.size >= 2], np.random.default_rng(v))
        # ---- gTEB: (b, s, kappa) per size class
        thetas, agg, lossA, lossB, th3, pick = {}, {}, {}, {}, {}, {}
        starts = fslib.default_starts(scale, sig, s2, c_teb)
        for m in MS:
            if m not in ep:
                continue
            S, q = ep[m]
            ft = fslib.fit_family({m: (ra[S], ra[q])}, [m], tau, scale, starts)
            thetas[m] = ft["theta"]
            lossA[m] = ft["loss"]
            F = [np.ones(q.size), shrink(m) * rl[S].mean(axis=1), post_mean(ra[S], tau, c_teb * sig, s2)]
            if m >= 2:
                F.append(l_scale(rl[S]))
            agg[m] = qr_smooth(np.column_stack(F), ra[q], tau)
        gf = gid[fit_rows]
        uq, inv, nn = np.unique(gf, return_inverse=True, return_counts=True)
        Sg = np.bincount(inv, weights=rl[fit_rows], minlength=uq.size)
        mo = nn[inv] - 1
        enc = shrink(mo) * np.where(mo > 0, (Sg[inv] - rl[fit_rows]) / np.maximum(mo, 1), 0.0)
        a2 = qr_smooth(np.column_stack([X[fit_rows], enc]), y[fit_rows], tau)
        r2 = y - X @ a2[:-1]
        # ---- gTEB3: support summarized on LEVEL-FREE residuals (mixed model), query scored with the two-step fixed part
        scale_l = float(np.std(rl[fit_rows]))
        for m in MS:
            if m in ep:
                S, q = ep[m]
                ft = fslib.fit_family({m: (rl[S], r2[q])}, [m], tau, scale_l)
                th3[m], lossB[m] = ft["theta"], ft["loss"]
                # SEL: per size, the channel with the smaller leave-one-out loss on the fit folds (same episodes)
                pick[m] = "A" if lossA[m] <= lossB[m] else "B"
        params.append(dict(fold=v, sigma=sig, s2=s2, c_teb=c_teb, c_mode=float(c_mode), gamma=gam, scale=scale,
                           thetas={int(m): [float(x) for x in th] for m, th in thetas.items()},
                           th3={int(m): [float(x) for x in th] for m, th in th3.items()}, pick={int(m): p for m, p in pick.items()},
                           lossA={int(m): float(x) for m, x in lossA.items()}, lossB={int(m): float(x) for m, x in lossB.items()},
                           agg={int(m): [float(x) for x in a] for m, a in agg.items()}, twostep_coef=float(a2[-1]), eb_ok=bool(eb['converged'])))
        print(f"  fold {v}: EB sigma={sig:.4f} s2={s2:.4f} h={s2 / sig:.1f} c_TEB={c_teb:.2f} c_mode={c_mode:.2f} gamma={gam:.2f} "
              f"| gTEB (b, log s, log kappa): " + " ".join(f"m{m}:({t[0]:+.2f},{t[1]:+.1f},{t[2]:+.1f})" for m, t in thetas.items())
              + " | channel picked: " + " ".join(f"m{m}:{p}" for m, p in pick.items()) + f" | {time.time() - t0:.0f}s", flush=True)
        # ---- test episodes of fold v
        test_groups = [g for g in range(G) if fold[g] == v]
        for m in MS:
            cand = [g for g in test_groups if rows_all[g].size >= m + 1]
            if len(cand) < 40 or m not in thetas:
                continue
            k = int(np.ceil(tau * m))
            for rep in range(REPS):
                er = np.random.default_rng([v, m, rep])
                idx = np.stack([er.choice(rows_all[g], m + 1, replace=False) for g in cand])
                S, q = idx[:, :m], idx[:, m]
                sc = {
                    "pooled": rq[q],
                    "OS": ra[q] - np.sort(ra[S], axis=1)[:, k - 1],
                    "MODE": ra[q] - post_mode(ra[S], tau, c_mode * sig, s2),
                    "TEB": ra[q] - post_mean(ra[S], tau, c_teb * sig, s2),
                    "BLUP": rl[q] - shrink(m) * rl[S].mean(axis=1),
                    "2STEP": r2[q] - a2[-1] * shrink(m) * rl[S].mean(axis=1),
                    "gTEB": ra[q] - fslib.rule(ra[S], tau, thetas[m], scale),
                    "gTEB3": r2[q] - fslib.rule(rl[S], tau, th3[m], scale_l),
                }
                F = [np.ones(q.size), shrink(m) * rl[S].mean(axis=1), post_mean(ra[S], tau, c_teb * sig, s2)]
                if m >= 2:
                    F.append(l_scale(rl[S]))
                sc["AGG"] = ra[q] - np.column_stack(F) @ agg[m]
                sc["SEL"] = sc["gTEB"] if pick[m] == "A" else sc["gTEB3"]
                half = er.permutation(len(cand)) % 2
                rec[m]["gid"].append(np.array(cand)); rec[m]["half"].append(half + 2 * rep + 1000 * v)
                rec[m]["smean"].append(rq[S].mean(axis=1))
                for name in METHODS:
                    s_ = sc[name]
                    adj = np.empty_like(s_)
                    for h in (0, 1):
                        adj[half == h] = s_[half == h] - conformal_offset(s_[half != h], tau)
                    rec[m][name].append(adj)                       # score minus the offset of the other half
    # ---------------------------------------------------------------- summaries
    out = dict(name=NAME, tau=tau, V=V, reps=REPS, params=params, by_m={})
    print(f"\n[{NAME}] tau={tau}: pinball loss relative to pooled (%), coverage, and paired z of each method against SEL "
          f"(z>0: method worse than SEL)")
    print(f"{'m':>3s} {'groups':>6s} " + " ".join(f"{k:>16s}" for k in METHODS))
    for m in MS:
        if not rec[m]["gid"]:
            continue
        g = np.concatenate(rec[m]["gid"])
        A = {k: np.concatenate(rec[m][k]) for k in METHODS}
        smean = np.concatenate(rec[m]["smean"])
        loss = {k: check(A[k], tau) for k in METHODS}
        cov = {k: float(np.mean(A[k] <= 0)) for k in METHODS}
        ug, inv = np.unique(g, return_inverse=True)
        gmean = {k: np.bincount(inv, weights=loss[k]) / np.bincount(inv) for k in METHODS}
        z = {}
        for k in METHODS:
            d = gmean[k] - gmean["SEL"]
            z[k] = float(d.mean() / (d.std(ddof=1) / np.sqrt(d.size) + 1e-300))
        base = loss["pooled"].mean()
        ter = np.quantile(smean, [1 / 3, 2 / 3])
        tcov = {k: [float(np.mean(A[k][smean <= ter[0]] <= 0)), float(np.mean(A[k][(smean > ter[0]) & (smean <= ter[1])] <= 0)),
                    float(np.mean(A[k][smean > ter[1]] <= 0))] for k in METHODS}
        out["by_m"][int(m)] = dict(groups=int(ug.size), loss={k: float(loss[k].mean()) for k in METHODS}, cov=cov, z_vs_SEL=z,
                                   cov_by_tercile=tcov)
        print(f"{m:3d} {ug.size:6d} " + " ".join(f"{100 * (loss[k].mean() / base - 1):+6.1f}% {cov[k]:.3f} {z[k]:+5.1f}" for k in METHODS))
    print("\ncoverage by tercile of the support mean (low / mid / high), m = 1 and 3:")
    for m in (1, 3):
        if m in out["by_m"]:
            print(f"  m={m}: " + " | ".join(f"{k} " + "/".join(f"{x:.2f}" for x in out['by_m'][m]['cov_by_tercile'][k]) for k in METHODS))
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
