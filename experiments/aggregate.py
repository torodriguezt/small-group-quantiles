"""Tables from the result files, and the checkpoint decision of 20 December.

  python experiments/aggregate.py --real results/real --blackbox results/blackbox --sim results/sim/sim.jsonl \
                                  --out results/tables

Written to --out (Markdown, plus cells.json with every number):
  real_main.md      per dataset and level: pinball loss relative to the pooled predictor (%), by support size
  real_summary.md   per method: mean relative loss, cells within 1 point of the best, wins and losses against FAM
                    by bootstrap over groups; coverage of FAM by size; coverage of the raw predictions
  blackbox.md       GPBoost, trees and networks against FAM on the same episodes: raw coverage, and loss with a
                    global offset and with size offsets
  sim.md            simulation: excess pinball loss by design and level
  checkpoint.md     the three criteria of the roadmap and the verdict

A "cell" is a (dataset, level, support size) with at least --min-groups groups. Group-level losses are averaged
over the fold assignments (seeds) before the bootstrap, so every group counts once.

Status: not executed.
"""
import argparse
import glob
import json
import os
import zlib
from collections import defaultdict

import numpy as np

FAM = "FAM"
POOLED = "pooled"
HIDE = ("FAM_A", "FAM_B")                      # components of FAM; shown in the ablation table only
ORDER = ["OS", "MODE_EB", "MODE", "EB", "TEB", "BLUP", "2STEP", "AURORA", "AURORA_KNN", "STACK", "FAM_A", "FAM_B",
         "FAM"]
GPB = ("GPB-FL", "GPB-TKC")


def fmt(x, nd=1, sign=True):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def best_of(c, key="rel"):
    """Smallest relative loss of the cell among the methods that count as competitors."""
    return min(v for k, v in c[key].items() if k != POOLED and k not in HIDE and v is not None)


def group_mean(g_list, M_list):
    """Average the rows of the matrices in M_list by group label (labels in g_list)."""
    g = np.concatenate(g_list)
    M = np.concatenate(M_list, axis=0)
    ug, inv = np.unique(g, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    out = np.column_stack([np.bincount(inv, weights=M[:, k]) / cnt for k in range(M.shape[1])])
    return ug, out


def boot_rel(L, k0, B, seed):
    """Bootstrap over groups of the relative loss 100 * (mean_k / mean_pooled - 1); returns a (B, K) array."""
    rng = np.random.default_rng(seed)
    G = L.shape[0]
    out = np.empty((B, L.shape[1]))
    for b in range(B):
        mu = L[rng.integers(0, G, G)].mean(axis=0)
        out[b] = 100.0 * (mu / mu[k0] - 1.0)
    return out


# ------------------------------------------------------------------------------------------ real, closed form
def load_real(folder):
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        js = json.load(open(f))
        if "by_m" not in js or "methods" not in js:
            continue
        npz = f[:-5] + ".npz"
        if os.path.exists(npz):
            runs[(js["name"], float(js["tau"]))].append((js, np.load(npz, allow_pickle=False)))
    return runs


def cells_real(runs, B, min_groups):
    cells = []
    for (name, tau), lst in sorted(runs.items()):
        methods = list(lst[0][0]["methods"])
        lst = [(js, z) for js, z in lst if list(js["methods"]) == methods]
        k0, sizes = methods.index(POOLED), lst[0][0]["sizes"]
        for m in sizes:
            have = [(js, z) for js, z in lst if f"g_{m}" in z.files]
            if not have:
                continue
            g = [z[f"g_{m}"] for _, z in have]
            _, L = group_mean(g, [z[f"L_{m}"] for _, z in have])
            _, C = group_mean(g, [z[f"C_{m}"] for _, z in have])
            _, R = group_mean(g, [z[f"R_{m}"] for _, z in have])
            mu = L.mean(axis=0)
            rel = 100.0 * (mu / mu[k0] - 1.0)
            bs = boot_rel(L, k0, B, seed=zlib.crc32(f"real|{name}|{tau}|{m}".encode()))
            lo, hi = np.quantile(bs, [0.025, 0.975], axis=0)
            cell = dict(name=name, tau=tau, m=int(m), groups=int(L.shape[0]), seeds=len(have), methods=methods,
                        rel=dict(zip(methods, rel.tolist())), lo=dict(zip(methods, lo.tolist())),
                        hi=dict(zip(methods, hi.tolist())), cov=dict(zip(methods, C.mean(axis=0).tolist())),
                        raw_cov=dict(zip(methods, R.mean(axis=0).tolist())), big=bool(L.shape[0] >= min_groups))
            if FAM in methods:
                kf = methods.index(FAM)
                d = bs - bs[:, [kf]]                              # method minus FAM, in points
                dlo, dhi = np.quantile(d, [0.025, 0.975], axis=0)
                cell["vs_fam"] = {nm: [float(rel[k] - rel[kf]), float(dlo[k]), float(dhi[k])]
                                  for k, nm in enumerate(methods)}
            cells.append(cell)
    return cells


def write_real(cells, out):
    if not cells:
        return
    methods = [m for m in ORDER if any(m in c["rel"] for c in cells)]
    main_cols = [m for m in methods if m not in HIDE]
    lines = ["# Real data, closed-form methods", "",
             "Pinball loss relative to the pooled predictor (%), every method with one conformal offset per support "
             "size. Mean over fold assignments; bold = best of the row. Brackets: 95% bootstrap interval over groups "
             f"for {FAM}.", ""]
    for key in sorted({(c["name"], c["tau"]) for c in cells}):
        sub = [c for c in cells if (c["name"], c["tau"]) == key]
        lines += [f"## {key[0]}, tau = {key[1]:g}", ""]
        rows = []
        for c in sub:
            best = min(c["rel"][m] for m in main_cols if m in c["rel"])
            row = [c["m"], c["groups"]]
            for m in main_cols:
                v = c["rel"].get(m)
                s = fmt(v)
                if v is not None and abs(v - best) < 1e-9:
                    s = f"**{s}**"
                if m == FAM and v is not None:
                    s += f" [{fmt(c['lo'][m])}, {fmt(c['hi'][m])}]"
                row.append(s)
            rows.append(row)
        lines += [md_table(["m", "groups"] + main_cols, rows), ""]
    open(os.path.join(out, "real_main.md"), "w").write("\n".join(lines) + "\n")

    big = [c for c in cells if c["big"]]
    lines = ["# Real data: summary", "", f"Cells with enough groups: {len(big)} "
             f"({len({c['name'] for c in big})} datasets).", ""]
    rows = []
    for m in methods:
        cs = [c for c in big if m in c["rel"]]
        if not cs:
            continue
        within = sum(c["rel"][m] <= best_of(c) + 1.0 for c in cs)
        worse = sum(1 for c in cs if "vs_fam" in c and c["vs_fam"][m][1] > 0)       # significantly worse than FAM
        better = sum(1 for c in cs if "vs_fam" in c and c["vs_fam"][m][2] < 0)      # significantly better than FAM
        rows.append([m, fmt(float(np.mean([c["rel"][m] for c in cs]))), f"{within}/{len(cs)}", worse, better])
    lines += [md_table(["method", "mean relative loss (%)", "cells within 1 point of the best",
                        f"cells significantly worse than {FAM}", f"cells significantly better than {FAM}"], rows), "",
              "Per dataset (mean relative loss, %):", ""]
    names = sorted({c["name"] for c in big})
    rows = [[m] + [fmt(float(np.mean([c["rel"][m] for c in big if c["name"] == n and m in c["rel"]]))
                       if any(c["name"] == n and m in c["rel"] for c in big) else None) for n in names]
            for m in methods]
    lines += [md_table(["method"] + names, rows), ""]
    if any(FAM in c["cov"] for c in big):
        lines += [f"## Coverage of {FAM} after the size offset", ""]
        rows = [[c["name"], f"{c['tau']:g}", c["m"], c["groups"], f"{c['cov'][FAM]:.3f}",
                 fmt(c["cov"][FAM] - c["tau"], 3)] for c in big if FAM in c["cov"]]
        lines += [md_table(["dataset", "tau", "m", "groups", "coverage", "deviation"], rows), ""]
    raw_m = [m for m in ("OS", "MODE_EB", "EB", "TEB", "BLUP", "2STEP") if any(m in c["raw_cov"] for c in big)]
    if raw_m:
        lines += ["## Coverage of the raw predictions (no offset)", "",
                  "The order statistic of rank k = ceil(tau m) covers k / (m + 1) under exchangeability.", ""]
        rows = []
        for c in big:
            k = min(max(int(np.ceil(c["tau"] * c["m"])), 1), c["m"])
            rows.append([c["name"], f"{c['tau']:g}", c["m"], f"{k / (c['m'] + 1):.3f}"]
                        + [f"{c['raw_cov'][m]:.3f}" if m in c["raw_cov"] else "—" for m in raw_m])
        lines += [md_table(["dataset", "tau", "m", "k/(m+1)"] + raw_m, rows), ""]
    open(os.path.join(out, "real_summary.md"), "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------ black boxes
def cells_blackbox(folder, B, min_groups):
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        js = json.load(open(f))
        npz = f[:-5] + ".npz"
        if "by_m" in js and os.path.exists(npz):
            runs[(js["name"], float(js["tau"]))].append((js, np.load(npz, allow_pickle=False)))
    cells = []
    for (name, tau), lst in sorted(runs.items()):
        methods = [str(x) for x in lst[0][1]["methods"]]
        lst = [(js, z) for js, z in lst if [str(x) for x in z["methods"]] == methods]
        if POOLED not in methods:
            continue
        k0 = methods.index(POOLED)
        m_all = np.concatenate([z["m"] for _, z in lst])
        g_all = np.concatenate([z["g"] for _, z in lst])
        RAW = np.concatenate([z["RAW"] for _, z in lst])
        AS = np.concatenate([z["ADJ_SIZE"] for _, z in lst])
        AG = np.concatenate([z["ADJ_GLOBAL"] for _, z in lst])
        alive = [k for k in range(len(methods)) if np.mean(np.isfinite(RAW[:, k])) > 0.5]      # drop failed models
        methods = [methods[k] for k in alive]
        RAW, AS, AG = RAW[:, alive], AS[:, alive], AG[:, alive]
        if POOLED not in methods:
            continue
        k0 = methods.index(POOLED)
        for m in sorted(np.unique(m_all).tolist()):
            cell = m_all == m
            ok = cell & np.all(np.isfinite(AS), axis=1) & np.all(np.isfinite(AG), axis=1)   # episodes valid for all
            if ok.sum() == 0:
                continue
            loss = lambda A: np.where(A < 0, (tau - 1.0) * A, tau * A)
            ug, Ls = group_mean([g_all[ok]], [loss(AS[ok])])
            _, Lg = group_mean([g_all[ok]], [loss(AG[ok])])
            mus, mug = Ls.mean(axis=0), Lg.mean(axis=0)
            rel_s = 100.0 * (mus / mus[k0] - 1.0)
            rel_g = 100.0 * (mug / mug[k0] - 1.0)
            bs = boot_rel(Ls, k0, B, seed=zlib.crc32(f"bb|{name}|{tau}|{m}".encode()))
            c = dict(name=name, tau=tau, m=int(m), groups=int(ug.size), episodes=int(ok.sum()), methods=methods,
                     rel_size=dict(zip(methods, rel_s.tolist())), rel_global=dict(zip(methods, rel_g.tolist())),
                     raw_cov={nm: float(np.mean(RAW[cell & np.isfinite(RAW[:, k]), k] <= 0))
                              if np.isfinite(RAW[cell, k]).any() else None for k, nm in enumerate(methods)},
                     cov_size=dict(zip(methods, np.mean(AS[ok] <= 0, axis=0).tolist())),
                     big=bool(ug.size >= min_groups))
            if FAM in methods:
                kf = methods.index(FAM)
                d = bs - bs[:, [kf]]
                dlo, dhi = np.quantile(d, [0.025, 0.975], axis=0)
                c["vs_fam"] = {nm: [float(rel_s[k] - rel_s[kf]), float(dlo[k]), float(dhi[k])]
                               for k, nm in enumerate(methods)}
            cells.append(c)
    return cells


def write_blackbox(cells, out):
    if not cells:
        return
    methods = [m for c in cells for m in c["methods"]]
    methods = sorted(set(methods), key=methods.index)
    lines = [f"# Black-box competitors against {FAM}, same episodes", "",
             "Per cell: coverage of the raw prediction / relative loss (%) with one global offset / relative loss (%) "
             "with one offset per support size. Relative to the pooled predictor with the same treatment.", ""]
    for key in sorted({(c["name"], c["tau"]) for c in cells}):
        sub = [c for c in cells if (c["name"], c["tau"]) == key]
        lines += [f"## {key[0]}, tau = {key[1]:g}", ""]
        cols = [m for m in methods if m != POOLED and any(m in c["rel_size"] for c in sub)]
        rows = []
        for c in sub:
            best = min(c["rel_size"][m] for m in cols if m in c["rel_size"])
            row = [c["m"], c["groups"]]
            for m in cols:
                rc = c["raw_cov"].get(m)
                if rc is None or m not in c["rel_size"]:
                    row.append("—")
                    continue
                txt = fmt(c["rel_size"][m])
                if abs(c["rel_size"][m] - best) < 1e-9:
                    txt = f"**{txt}**"
                row.append(f"{rc:.2f} / {fmt(c['rel_global'][m])} / {txt}")
            rows.append(row)
        lines += [md_table(["m", "groups"] + cols, rows), ""]
    big = [c for c in cells if c["big"] and "vs_fam" in c]
    if big:
        lines += [f"## Against {FAM} with size offsets (cells with enough groups)", ""]
        rows = []
        for m in methods:
            if m in (FAM, POOLED):
                continue
            cs = [c for c in big if m in c["vs_fam"]]
            if not cs:
                continue
            worse = sum(1 for c in cs if c["vs_fam"][m][1] > 0)
            better = sum(1 for c in cs if c["vs_fam"][m][2] < 0)
            rows.append([m, fmt(float(np.mean([c["rel_size"][m] for c in cs]))),
                         fmt(float(np.mean([c["rel_size"][FAM] for c in cs]))), worse, better, len(cs)])
        lines += [md_table(["method", "mean relative loss (%)", f"{FAM} on the same cells",
                            f"cells significantly worse than {FAM}", f"cells significantly better than {FAM}",
                            "cells"], rows), ""]
    open(os.path.join(out, "blackbox.md"), "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------ simulation
def table_sim(path, out):
    if not path or not os.path.exists(path):
        return []
    runs = defaultdict(list)
    failed = 0
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "error" in r:
            failed += 1
            continue
        runs[(r["design"], float(r["tau"]))].append(r)
    if not runs:
        return []
    methods = [m for m in [POOLED] + ORDER if any(m in r["methods"] for rr in runs.values() for r in rr)]
    show = [m for m in methods if m not in ("MODE_EB", "EB")]
    lines = ["# Simulation", "",
             "Excess pinball loss over the true conditional quantile (x100), mean over replicates (standard error). "
             "All methods share folds and size offsets. Last columns: FAM against the better of TEB and BLUP, and "
             "against 2STEP (%).", ""]
    rows, summary = [], []
    for (design, tau), rr in sorted(runs.items()):
        mean = {m: float(np.mean([r["methods"][m]["excess"] for r in rr if m in r["methods"]])) for m in methods}
        se = {m: float(np.std([r["methods"][m]["excess"] for r in rr if m in r["methods"]], ddof=1) / np.sqrt(len(rr)))
              if len(rr) > 1 else float("nan") for m in methods}
        cal = float(np.mean([r["methods"][FAM]["cal_error"] for r in rr])) if FAM in methods else float("nan")
        ref = min(mean.get("TEB", np.inf), mean.get("BLUP", np.inf))
        v1 = 100 * (mean[FAM] / ref - 1) if FAM in mean and np.isfinite(ref) else float("nan")
        v2 = 100 * (mean[FAM] / mean["2STEP"] - 1) if FAM in mean and "2STEP" in mean else float("nan")
        rows.append([design, f"{tau:g}", len(rr)] + [f"{mean[m]:.2f} ({se[m]:.2f})" for m in show]
                    + [fmt(v1, 0) + "%", fmt(v2, 0) + "%", f"{cal:.3f}"])
        summary.append(dict(design=design, tau=tau, reps=len(rr), mean=mean, se=se, fam_vs_best_teb_blup=v1,
                            fam_vs_2step=v2, fam_cal_error=cal))
    lines += [md_table(["design", "tau", "reps"] + show + ["FAM vs best(TEB, BLUP)", "FAM vs 2STEP", "cal. error FAM"],
                       rows), ""]
    if failed:
        lines += [f"{failed} runs failed (see the 'error' lines of {path}).", ""]
    if FAM in methods:
        lines += ["## Coverage of FAM by training size (mean over replicates)", ""]
        rows = []
        for (design, tau), rr in sorted(runs.items()):
            sizes = sorted({int(k) for r in rr for k in r["methods"][FAM]["cov_by"]})
            rows.append([design, f"{tau:g}"] + [
                f"{np.mean([r['methods'][FAM]['cov_by'][str(n)] for r in rr if str(n) in r['methods'][FAM]['cov_by']]):.3f}"
                for n in sizes])
        lines += [md_table(["design", "tau"] + [f"n={n}" for n in sizes], rows), ""]
    open(os.path.join(out, "sim.md"), "w").write("\n".join(lines) + "\n")
    return summary


# ------------------------------------------------------------------------------------------ checkpoint
def checkpoint(cells, bb_cells, out, need_datasets=5, near=1.0, margin=2.0, share1=0.85, share2=0.40):
    big = [c for c in cells if c["big"] and FAM in c["rel"]]
    lines = ["# Checkpoint of 20 December", ""]
    if not big:
        lines += [f"No real-data cells with the method {FAM} were found: nothing to decide."]
        open(os.path.join(out, "checkpoint.md"), "w").write("\n".join(lines) + "\n")
        return dict(verdict="NO DATA")
    datasets = sorted({c["name"] for c in big})
    # 1. within `near` points of the best method (FAM_A and FAM_B are components of FAM and do not count)
    c1 = [c["rel"][FAM] <= best_of(c) + near for c in big]
    # 2. beats the best of BLUP, 2STEP and GPBoost (with size offsets) by `margin` points
    bb = {(c["name"], c["tau"], c["m"]): c for c in bb_cells if c["big"] and FAM in c["rel_size"]}
    # 1b. the same with the black boxes among the competitors: in the cells of the black-box table, FAM must
    #     also be within `near` points of the best black box ON THE EPISODES OF THAT TABLE (paired comparison)
    c1b, with_bb, bad_bb = [], 0, []
    for c, ok in zip(big, c1):
        b = bb.get((c["name"], c["tau"], c["m"]))
        if b is not None:
            rivals = {k: v for k, v in b["rel_size"].items() if k not in (FAM, POOLED) and k not in HIDE and v is not None}
            if rivals:
                with_bb += 1
                k_best = min(rivals, key=rivals.get)
                if b["rel_size"][FAM] > rivals[k_best] + near:
                    ok = False
                    bad_bb.append([c["name"], f"{c['tau']:g}", c["m"], b["groups"], fmt(b["rel_size"][FAM]), k_best,
                                   fmt(rivals[k_best])])
        c1b.append(ok)
    c2, c2_closed, with_gpb = [], [], 0
    for c in big:
        base = [c["rel"][k] for k in ("BLUP", "2STEP") if k in c["rel"]]
        ok_closed = bool(base) and c["rel"][FAM] <= min(base) - margin
        ok = ok_closed
        b = bb.get((c["name"], c["tau"], c["m"]))
        gp = [b["rel_size"][k] for k in GPB if b is not None and k in b["rel_size"]]
        if gp:
            with_gpb += 1
            ok = ok and b["rel_size"][FAM] <= min(gp) - margin
        c2.append(ok)
        c2_closed.append(ok_closed)
    # 3. coverage by size
    dev = np.array([abs(c["cov"][FAM] - c["tau"]) for c in big])
    ok3 = bool(np.mean(dev <= 0.01) >= 0.90 and dev.max() <= 0.02)
    s1, s2, s1b = float(np.mean(c1)), float(np.mean(c2)), float(np.mean(c1b))
    ok1, ok2, okd = s1 >= share1, s2 >= share2, len(datasets) >= need_datasets
    ok1b = s1b >= share1
    verdict = "GO" if (ok1 and ok1b and ok2 and ok3 and okd) else "NO-GO"
    lines += [f"**Verdict: {verdict}**", "",
              md_table(["criterion", "result", "threshold", "met"], [
                  ["real datasets with enough groups", f"{len(datasets)} ({', '.join(datasets)})", f">= {need_datasets}",
                   "yes" if okd else "no"],
                  [f"1. {FAM} within {near:g} point of the best closed-form method",
                   f"{sum(c1)}/{len(c1)} cells ({100 * s1:.0f}%)", f">= {100 * share1:.0f}%", "yes" if ok1 else "no"],
                  [f"1b. the same with the black boxes among the competitors ({with_bb} cells have them)",
                   f"{sum(c1b)}/{len(c1b)} cells ({100 * s1b:.0f}%)", f">= {100 * share1:.0f}%", "yes" if ok1b else "no"],
                  [f"2. {FAM} beats the best of BLUP, 2STEP and GPBoost by {margin:g} points",
                   f"{sum(c2)}/{len(c2)} cells ({100 * s2:.0f}%)", f">= {100 * share2:.0f}%", "yes" if ok2 else "no"],
                  [f"3. coverage of {FAM} by size", f"max deviation {dev.max():.3f}, {100 * np.mean(dev <= 0.01):.0f}% of "
                   f"cells within 0.01", "90% within 0.01, none beyond 0.02", "yes" if ok3 else "no"]]), "",
              f"Criterion 2 used GPBoost in {with_gpb} of {len(big)} cells (those present in the black-box results); "
              f"against BLUP and 2STEP alone it holds in {sum(c2_closed)}/{len(c2_closed)} cells.", ""]
    if with_gpb == 0:
        lines += ["GPBoost results were not found, so criterion 2 is NOT fully evaluated: run "
                  "experiments/run_blackbox.py before taking the decision.", ""]
    lines += ["Criterion 1b was added on 30 Nov 2026: in the first run criterion 1 compared against the closed-form "
              "methods only, and the embedding network was ahead in many cells. The verdict needs both.", ""]
    if bad_bb:
        lines += [f"Cells where {FAM} is more than {near:g} point behind the best black box (black-box table):", "",
                  md_table(["dataset", "tau", "m", "groups", FAM, "best black box", "its loss"], bad_bb), ""]
    lines += [f"Cells where {FAM} is more than one point behind the best closed-form method:", ""]
    bad = [[c["name"], f"{c['tau']:g}", c["m"], c["groups"], fmt(c["rel"][FAM]),
            min((k for k in c["rel"] if k != POOLED and k not in HIDE), key=lambda k: c["rel"][k]), fmt(best_of(c))]
           for c, ok in zip(big, c1) if not ok]
    lines += [md_table(["dataset", "tau", "m", "groups", FAM, "best method", "its loss"], bad) if bad else "none", ""]
    if verdict == "NO-GO":
        lines += ["If the criteria are not met, the fallback of the roadmap is a diagnosis paper (exact results, "
                  "two-ends theorem, the hockey-stick fact and the calibration layer) for TMLR or UAI.", ""]
    open(os.path.join(out, "checkpoint.md"), "w").write("\n".join(lines) + "\n")
    return dict(verdict=verdict, datasets=datasets, share_within=s1, share_within_blackbox=s1b, share_beats=s2,
                max_cov_dev=float(dev.max()), cells=len(big), cells_with_gpboost=with_gpb, cells_with_blackbox=with_bb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", default="results/real")
    ap.add_argument("--blackbox", default="results/blackbox")
    ap.add_argument("--sim", default="results/sim/sim.jsonl")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--min-groups", type=int, default=200, help="groups a cell needs to count in summaries")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cells = cells_real(load_real(a.real), a.boot, a.min_groups) if os.path.isdir(a.real) else []
    write_real(cells, a.out)
    bb_cells = cells_blackbox(a.blackbox, a.boot, a.min_groups) if os.path.isdir(a.blackbox) else []
    write_blackbox(bb_cells, a.out)
    sim = table_sim(a.sim, a.out)
    verdict = checkpoint(cells, bb_cells, a.out)
    json.dump(dict(real=cells, blackbox=bb_cells, sim=sim, checkpoint=verdict),
              open(os.path.join(a.out, "cells.json"), "w"), indent=1, default=float)
    print(f"real cells: {len(cells)}, black-box cells: {len(bb_cells)}, simulation settings: {len(sim)}")
    print("checkpoint:", verdict)
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
