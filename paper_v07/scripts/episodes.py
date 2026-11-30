#!/usr/bin/env python3
"""Two diagnostics computed from the per-episode files of experiments/run_blackbox*.py.

Each file <dataset>_tau<tau>_seed<seed>.npz has one row per episode: its support size m, its group g and, for every
method, the signed score y - q_hat before (RAW) and after the conformal offset of its size (ADJ_SIZE).

  natural size   A group with exactly m + 1 rows gives, in an episode of size m, the situation of deployment: m
                 observations and a new one. The coverage on those episodes checks the deployment statement of the
                 coverage theorem, which assumes that the size of a group carries no information.
  crossing       The episodes do not depend on the level (their seed is [seed, fold, 7919, repetition]), so the three
                 calibrated quantiles of an episode are y minus its three scores, and they are out of order when the
                 scores are not nonincreasing in the level.
  interval       For the same reason the band between the calibrated quantiles of the lowest and the highest level is
                 known for each episode: it contains y when the first score is nonnegative and the last nonpositive,
                 and its width is the difference of the two scores. Widths are reported as a reduction over the
                 pooled predictor on the same episodes.

Used by prov_figures.py (seed 0) and by make_tables.py (final run).
"""
import glob
import os
import re

import numpy as np

TAUS = (0.05, 0.5, 0.95)
SIZES = (1, 2, 3, 5)
MIN_EPISODES = 200


def group_sizes(data, name):
    """label of the group -> number of rows, from <data>/<name>.npz; None if the file is missing."""
    path = os.path.join(data, name + ".npz") if data else None
    if not path or not os.path.exists(path):
        return None
    u, c = np.unique(np.load(path, allow_pickle=False)["gid"], return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


def runs(folder, name, taus=TAUS):
    """One dict {tau: file} per seed that has every level."""
    by_seed = {}
    for tau in taus:
        for f in glob.glob(os.path.join(folder, f"{name}_tau{tau:g}_seed*.npz")) if folder else []:
            seed = int(re.search(r"_seed(\d+)\.npz$", f).group(1))
            by_seed.setdefault(seed, {})[tau] = f
    return [by_seed[s] for s in sorted(by_seed) if len(by_seed[s]) == len(taus)]


def _column(z, method, key="ADJ_SIZE"):
    names = [str(x) for x in z["methods"]]
    return z[key][:, names.index(method)] if method in names else None


def natural_coverage(folder, data, names, method, taus=TAUS, sizes=SIZES):
    """out[name][tau] = (coverage on groups of natural size, episodes, coverage on larger groups, episodes)."""
    out = {}
    for name in names:
        size = group_sizes(data, name)
        if size is None:
            continue
        acc = {tau: [[], []] for tau in taus}
        for run in runs(folder, name, taus):
            for tau in taus:
                z = np.load(run[tau], allow_pickle=False)
                s = _column(z, method)
                if s is None:
                    continue
                m = z["m"]
                n = np.array([size.get(int(g), 0) for g in z["g"]])
                ok = np.isfinite(s) & np.isin(m, sizes)
                acc[tau][0].append(s[ok & (n == m + 1)] <= 0)
                acc[tau][1].append(s[ok & (n > m + 1)] <= 0)
        row = {}
        for tau in taus:
            nat = np.concatenate(acc[tau][0]) if acc[tau][0] else np.zeros(0)
            big = np.concatenate(acc[tau][1]) if acc[tau][1] else np.zeros(0)
            row[tau] = (float(nat.mean()) if nat.size else None, int(nat.size),
                        float(big.mean()) if big.size else None, int(big.size))
        if any(v[1] + v[3] for v in row.values()):
            out[name] = row
    return out


def crossing(folder, names, methods, taus=TAUS, sizes=SIZES):
    """out[name][method] = share of the episodes whose calibrated quantiles are out of order; out[name]["episodes"]."""
    out = {}
    for name in names:
        hits = {me: [] for me in methods}
        for run in runs(folder, name, taus):
            zs = [np.load(run[tau], allow_pickle=False) for tau in taus]
            if not all(np.array_equal(zs[0][k], z[k]) for z in zs[1:] for k in ("m", "g", "fold", "rep")):
                print(f"episodes.crossing: {name}: the episodes differ between levels in {run[taus[0]]}; run skipped")
                continue
            for me in methods:
                cols = [_column(z, me) for z in zs]
                if any(c is None for c in cols):
                    continue
                s = np.stack(cols, 1)
                s = s[np.isfinite(s).all(1) & np.isin(zs[0]["m"], sizes)]
                hits[me].append(np.any(s[:, :-1] < s[:, 1:], axis=1))
        row = {me: float(np.concatenate(v).mean()) for me, v in hits.items() if v and sum(x.size for x in v)}
        if row:
            row["episodes"] = max(sum(x.size for x in v) for v in hits.values() if v)
            out[name] = row
    return out


def interval(folder, names, methods, base="pooled", taus=TAUS, sizes=SIZES):
    """out[name][method] = (share of the episodes inside the band, reduction of its mean width over `base` in %)."""
    out = {}
    lo, hi = min(taus), max(taus)
    for name in names:
        acc = {me: [[], [], []] for me in methods}
        for run in runs(folder, name, taus):
            a, b = np.load(run[lo], allow_pickle=False), np.load(run[hi], allow_pickle=False)
            if not all(np.array_equal(a[k], b[k]) for k in ("m", "g", "fold", "rep")):
                continue
            p0, p1 = _column(a, base), _column(b, base)
            for me in methods:
                s0, s1 = _column(a, me), _column(b, me)
                if s0 is None or s1 is None or p0 is None:
                    continue
                ok = np.isfinite(s0) & np.isfinite(s1) & np.isfinite(p0) & np.isfinite(p1) & np.isin(a["m"], sizes)
                acc[me][0].append((s0[ok] >= 0) & (s1[ok] <= 0))
                acc[me][1].append(s0[ok] - s1[ok])
                acc[me][2].append(p0[ok] - p1[ok])
        row = {}
        for me, (inside, width, ref) in acc.items():
            if inside and sum(x.size for x in inside):
                row[me] = (float(np.concatenate(inside).mean()),
                           float(100 * (1 - np.concatenate(width).mean() / np.concatenate(ref).mean())))
        if row:
            out[name] = row
    return out


def summary(nat, cross, ours, taus=TAUS, band=None):
    """Numbers quoted in the text: mean and largest |coverage - tau| at natural size, mean crossing rate (%) by method."""
    dev = [abs(v[tau][0] - tau) for v in nat.values() for tau in taus if v[tau][1] >= MIN_EPISODES]
    rate = {}
    for me in sorted({k for r in cross.values() for k in r if k != "episodes"}):
        v = [100 * r[me] for r in cross.values() if me in r]
        rate[me] = float(np.mean(v))
    width, inside = {}, {}
    for me in sorted({k for r in (band or {}).values() for k in r}):
        inside[me] = float(np.mean([r[me][0] for r in band.values() if me in r]))
        width[me] = float(np.mean([r[me][1] for r in band.values() if me in r]))
    return dict(dev_mean=float(np.mean(dev)) if dev else None, dev_max=float(np.max(dev)) if dev else None,
                datasets=sum(1 for v in nat.values() if all(v[tau][1] >= MIN_EPISODES for tau in taus)), crossing=rate,
                inside=inside, width=width)


def table(nat, cross, names, labels, ours, others, taus=TAUS, mark=None, band=None):
    """LaTeX tabular: coverage of `ours` at natural size by level, and crossing rate (%) of `ours` and `others`.

    others: sequence of (label, key). A dash stands for fewer than MIN_EPISODES episodes of natural size.
    """
    cols = [(lab, key) for lab, key in others if any(key in cross.get(d, {}) for d in names)]
    head = ["Dataset"] + [f"{tau:g}" for tau in taus] + ["Episodes", "HSS"] + [lab for lab, _ in cols]
    wcols = [(lab, key) for lab, key in [("HSS", ours)] + list(others) if any(key in (band or {}).get(d, {}) for d in names)]
    head += [lab for lab, _ in wcols]
    rows, means = [], [[] for _ in range(len(taus) + 1 + len(cols) + len(wcols))]
    for d in names:
        if d not in nat and d not in cross:
            continue
        r = [labels.get(d, d)]
        v = nat.get(d)
        for j, tau in enumerate(taus):
            if v and v[tau][1] >= MIN_EPISODES:
                r.append(f"{v[tau][0]:.3f}")
                means[j].append(v[tau][0])
            else:
                r.append("--")
        r.append(f"{v[taus[0]][1]:,}".replace(",", "{,}") if v else "--")
        for j, key in enumerate([ours] + [k for _, k in cols]):
            x = cross.get(d, {}).get(key)
            r.append("--" if x is None else f"{100 * x:.1f}")
            if x is not None:
                means[len(taus) + j].append(100 * x)
        for j, (_, key) in enumerate(wcols):
            x = (band or {}).get(d, {}).get(key)
            r.append("--" if x is None else f"{x[1]:.0f}")
            if x is not None:
                means[len(taus) + 1 + len(cols) + j].append(x[1])
        rows.append(r)
    last = ["Mean"] + [f"{np.mean(v):.3f}" if v else "--" for v in means[:len(taus)]] + [""]
    last += [f"{np.mean(v):.1f}" if v else "--" for v in means[len(taus):len(taus) + 1 + len(cols)]]
    last += [f"{np.mean(v):.0f}" if v else "--" for v in means[len(taus) + 1 + len(cols):]]
    ncross = 1 + len(cols)
    out = ["% Written by scripts/episodes.py" + (f" ({mark})" if mark else "") + ". Do not edit by hand.",
           "\\begin{tabular}{@{}l" + "r" * (len(taus) + 1) + "r" * ncross + "r" * len(wcols) + "@{}}", "\\toprule",
           " & \\multicolumn{" + str(len(taus) + 1) + "}{c}{Coverage at natural size, level $\\tau$} & \\multicolumn{"
           + str(ncross) + "}{c}{Crossing (\\%)}"
           + (" & \\multicolumn{" + str(len(wcols)) + "}{c}{Narrower band (\\%)}" if wcols else "") + " \\\\",
           "\\cmidrule(lr){2-" + str(len(taus) + 2) + "}\\cmidrule(lr){" + str(len(taus) + 3) + "-"
           + str(len(taus) + 2 + ncross) + "}"
           + ("\\cmidrule(l){" + str(len(taus) + 3 + ncross) + "-" + str(len(taus) + 2 + ncross + len(wcols)) + "}" if wcols else ""),
           " & ".join(head) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows] + ["\\midrule", " & ".join(last) + " \\\\", "\\bottomrule",
                                                      "\\end{tabular}"]
    return "\n".join(out) + "\n"
