"""What does the optimal 1-shot quantile rule look like on real data?

For groups with >= 2 rows take random ordered pairs (r1, r2) of residuals of a pooled least-squares fit (no group
information). The optimal prediction of the tau-quantile of r2 from r1 is the conditional quantile curve
Q_tau(r2 | r1), which can be estimated directly because there are thousands of groups. We print it by decile of r1
and compare its shape with what each family can produce:
    order statistic / posterior mode : slope 1 (then clipped)      BLUP : a straight line with slope w < 1
    ALD posterior mean (TEB)         : bounded sigmoid, range [-(1-tau)h/c, tau h/c]
Also: are the 0.05 and 0.95 curves parallel (group effect = location shift) or do they fan out (scale effects)?

Run:  python -I oneshot_curve.py <data: .npz or listings.csv.gz> <name>
"""
import sys

import numpy as np

path, name = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)


def load_airbnb(p):
    import pandas as pd
    df = pd.read_csv(p, low_memory=False)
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


if path.endswith(".npz"):
    d = np.load(path, allow_pickle=False)
    y, X, gid = d["y"], d["X"].astype(float), d["gid"]
else:
    y, X, gid = load_airbnb(path)

beta, *_ = np.linalg.lstsq(X, y, rcond=None)
r = y - X @ beta
order = np.argsort(gid, kind="stable")
_, start, cnt = np.unique(gid[order], return_index=True, return_counts=True)
multi = np.where(cnt >= 2)[0]
print(f"[{name}] rows {y.size}, groups {cnt.size}, groups with >= 2 rows {multi.size}, residual sd {r.std():.3f}")

# variance components from pairs: Cov(r1, r2) = between-group variance
R1, R2 = [], []
for rep in range(40):
    u = rng.random(multi.size)
    i1 = (u * cnt[multi]).astype(int)
    i2 = (i1 + 1 + (rng.random(multi.size) * (cnt[multi] - 1)).astype(int)) % cnt[multi]
    R1.append(r[order[start[multi] + i1]]); R2.append(r[order[start[multi] + i2]])
r1, r2 = np.concatenate(R1), np.concatenate(R2)
s2_between = np.cov(r1, r2)[0, 1]
print(f"   between-group variance {s2_between:.3f} (sd {np.sqrt(max(s2_between, 0)):.3f}), within {r1.var() - s2_between:.3f}; "
      f"BLUP 1-shot slope w = {s2_between / r1.var():.2f}")

edges = np.quantile(r1, np.linspace(0, 1, 11))
print("   decile of r1 | mean r1 |  Q05(r2)  Q50(r2)  Q95(r2) | Q95-Q05 |  share r2<=r1")
for j in range(10):
    sel = (r1 >= edges[j]) & (r1 <= edges[j + 1])
    q = np.quantile(r2[sel], [0.05, 0.5, 0.95])
    print(f"   {j + 1:6d}       | {r1[sel].mean():+7.3f} | {q[0]:+8.3f} {q[1]:+8.3f} {q[2]:+8.3f} | {q[2] - q[0]:7.3f} | {np.mean(r2[sel] <= r1[sel]):.2f}")
print(f"   overall share of r2 <= r1 (coverage of the locked order statistic at n=1): {np.mean(r2 <= r1):.3f}")


def qr_smooth(F, yv, tau, eps):
    from scipy.optimize import minimize
    from scipy.special import expit

    def f(b):
        e = yv - F @ b
        z = -e / eps
        sp = np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))
        return np.mean(tau * e + eps * sp), -(F.T @ (tau - expit(z))) / e.size
    x0 = np.linalg.lstsq(F, yv, rcond=None)[0]
    return minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=4000, gtol=1e-9, ftol=1e-14)).x


med = np.median(r1)
print("   linear and two-slope quantile regressions of r2 on r1 (slope below / above the median of r1):")
for tau in (0.05, 0.5, 0.95):
    b_lin = qr_smooth(np.column_stack([np.ones_like(r1), r1]), r2, tau, 0.005)
    b_h = qr_smooth(np.column_stack([np.ones_like(r1), np.minimum(r1 - med, 0), np.maximum(r1 - med, 0)]), r2, tau, 0.005)
    def loss(pred):
        e = r2 - pred
        return np.mean(e * (tau - (e < 0)))
    l_const = loss(np.quantile(r2, tau)); l_lin = loss(b_lin[0] + b_lin[1] * r1)
    l_h = loss(b_h[0] + b_h[1] * np.minimum(r1 - med, 0) + b_h[2] * np.maximum(r1 - med, 0))
    l_os = loss(r1 + np.quantile(r2 - r1, tau))
    # hockey stick with unit slope (the shape of the posterior mode): knot chosen on a grid, then the best offset
    best_hs = np.inf
    for knot in np.quantile(r1, np.linspace(0.05, 0.95, 19)):
        stat = np.maximum(r1, knot) if tau > 0.5 else (np.minimum(r1, knot) if tau < 0.5 else r1)
        best_hs = min(best_hs, loss(stat + np.quantile(r2 - stat, tau)))
    print(f"   tau={tau:<4}: slope {b_lin[1]:.2f} | below {b_h[1]:.2f}, above {b_h[2]:.2f} | pinball: pooled {l_const:.4f}, "
          f"r1+offset {l_os:.4f} ({100 * (l_os / l_const - 1):+.1f}%), line {l_lin:.4f} ({100 * (l_lin / l_const - 1):+.1f}%), "
          f"two slopes {l_h:.4f} ({100 * (l_h / l_const - 1):+.1f}%), clipped identity {best_hs:.4f} ({100 * (best_hs / l_const - 1):+.1f}%)")
