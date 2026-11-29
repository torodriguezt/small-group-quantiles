"""The optimal one-shot quantile rule on real data (the "hockey stick" of the roadmap, result R5).

For groups with at least two rows take random ordered pairs (r1, r2) of residuals of a pooled least-squares fit
(no group information). The best prediction of the tau-quantile of r2 from r1 is the conditional quantile curve
Q_tau(r2 | r1), which can be estimated directly because there are thousands of groups. The script reports it by
decile of r1 and compares, by pinball loss, four shapes a method can produce:
    pooled             a constant (ignores the group)
    order statistic    r1 plus an offset (slope one: the locked posterior mode)
    line               a + b r1 (the shrunken mean of a Gaussian mixed model)
    two slopes         a + b_low min(r1 - med, 0) + b_high max(r1 - med, 0)
    clipped identity   max(r1, knot) + offset for tau > 1/2, min(r1, knot) + offset for tau < 1/2 (hockey stick
                       with unit slope: the shape of the posterior mode with a tuned scale)

  python experiments/oneshot_curve.py --data data/vehicles.npz --out results/oneshot

Status: the computation is the one run on 29 Nov 2026 (prototypes/codigo/oneshot_curve.py); this version
reads the .npz files and writes a JSON, and has not been executed.
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import numpy as np  # noqa: E402

from teb.baselines import qr_smooth  # noqa: E402
from teb.datasets import load_npz  # noqa: E402
from teb.episodes import group_rows  # noqa: E402
from teb.stats import check_loss  # noqa: E402


def analyse(y, X, gid, name, draws=40, seed=0, taus=(0.05, 0.5, 0.95)):
    rng = np.random.default_rng(seed)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    _, rows = group_rows(gid)
    multi = [g for g in rows if g.size >= 2]
    cnt = np.array([g.size for g in multi])
    order = np.concatenate(multi)                                # the rows of each group, one group after another
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    R1, R2 = [], []
    for _ in range(draws):
        i1 = (rng.random(cnt.size) * cnt).astype(int)
        i2 = (i1 + 1 + (rng.random(cnt.size) * (cnt - 1)).astype(int)) % cnt
        R1.append(r[order[start + i1]])
        R2.append(r[order[start + i2]])
    r1, r2 = np.concatenate(R1), np.concatenate(R2)
    s2b = float(np.cov(r1, r2)[0, 1])
    out = dict(name=name, rows=int(y.size), groups=int(len(rows)), groups_ge2=int(len(multi)),
               residual_sd=float(r.std()), between_var=s2b, within_var=float(r1.var() - s2b),
               blup_slope=float(s2b / r1.var()), share_r2_le_r1=float(np.mean(r2 <= r1)), deciles=[], shapes={})
    edges = np.quantile(r1, np.linspace(0, 1, 11))
    for j in range(10):
        sel = (r1 >= edges[j]) & (r1 <= edges[j + 1])
        q = np.quantile(r2[sel], [0.05, 0.5, 0.95])
        out["deciles"].append(dict(decile=j + 1, mean_r1=float(r1[sel].mean()), q05=float(q[0]), q50=float(q[1]),
                                   q95=float(q[2]), share_r2_le_r1=float(np.mean(r2[sel] <= r1[sel]))))
    med = float(np.median(r1))
    ones = np.ones_like(r1)
    for tau in taus:
        loss = lambda pred: float(np.mean(check_loss(r2 - pred, tau)))
        b_lin = qr_smooth(np.column_stack([ones, r1]), r2, tau, eps_rel=0.005)
        lo_, hi_ = np.minimum(r1 - med, 0), np.maximum(r1 - med, 0)
        b_two = qr_smooth(np.column_stack([ones, lo_, hi_]), r2, tau, eps_rel=0.005)
        best_clip = np.inf
        for knot in np.quantile(r1, np.linspace(0.05, 0.95, 19)):
            stat = np.maximum(r1, knot) if tau > 0.5 else (np.minimum(r1, knot) if tau < 0.5 else r1)
            best_clip = min(best_clip, loss(stat + np.quantile(r2 - stat, tau)))
        out["shapes"][f"{tau:g}"] = dict(
            slope=float(b_lin[1]), slope_below=float(b_two[1]), slope_above=float(b_two[2]),
            pooled=loss(np.quantile(r2, tau)), order_statistic=loss(r1 + np.quantile(r2 - r1, tau)),
            line=loss(b_lin[0] + b_lin[1] * r1), two_slopes=loss(b_two[0] + b_two[1] * lo_ + b_two[2] * hi_),
            clipped_identity=float(best_clip))
    return out


def show(o):
    print(f"[{o['name']}] rows {o['rows']}, groups {o['groups']}, with >= 2 rows {o['groups_ge2']}; residual sd "
          f"{o['residual_sd']:.3f}; between-group variance {o['between_var']:.3f}, within {o['within_var']:.3f}; "
          f"slope of the mixed-model rule {o['blup_slope']:.2f}")
    print("   decile of r1 | mean r1 |  Q05(r2)  Q50(r2)  Q95(r2) | Q95-Q05 | share r2 <= r1")
    for d in o["deciles"]:
        print(f"   {d['decile']:6d}       | {d['mean_r1']:+7.3f} | {d['q05']:+8.3f} {d['q50']:+8.3f} {d['q95']:+8.3f} | "
              f"{d['q95'] - d['q05']:7.3f} | {d['share_r2_le_r1']:.2f}")
    for tau, s in o["shapes"].items():
        rel = lambda k: f"{100 * (s[k] / s['pooled'] - 1):+.1f}%"
        print(f"   tau={tau}: slope {s['slope']:.2f}; below the median {s['slope_below']:.2f}, above {s['slope_above']:.2f} | "
              f"loss vs pooled: order statistic {rel('order_statistic')}, line {rel('line')}, two slopes "
              f"{rel('two_slopes')}, clipped identity {rel('clipped_identity')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="one or more .npz files")
    ap.add_argument("--out", default="results/oneshot")
    ap.add_argument("--draws", type=int, default=40, help="random pairs per group")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for path in a.data:
        name = os.path.splitext(os.path.basename(path))[0]
        y, X, gid = load_npz(path)
        o = analyse(y, X, gid, name, draws=a.draws)
        show(o)
        json.dump(o, open(os.path.join(a.out, name + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
