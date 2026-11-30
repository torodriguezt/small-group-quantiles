#!/usr/bin/env python3
"""PROVISIONAL figures of the 8-page version, from what exists on 30 Nov 2026 (final ones: make_figures.py).

  figures/provisional/fig1_hook_prov.pdf   coverage on Airbnb by support size, four panels. Source: the first full run
      (29 Nov, three fold assignments), read from the Markdown tables copied to repo/docs/corrida_2026-11-29: raw
      coverage of GPBoost (Fisher-Laplace) and of the exact mode and the exact mean at the marginal-likelihood scales,
      and coverage of the trained family of that run after its size offset.
  figures/provisional/fig_bars_prov.pdf    mean reduction of the pinball loss by support size. Source: the run with
      ONE fold assignment of 30 Nov (repo/results/diag/bb and bbk): the family on the selected backbone (FAM1_BB)
      against the mixed-model predictor, TEB, LightGBM and the embedding network, same episodes, cells with at least
      200 groups.

  tables/tab_main8.tex   main table by level and dataset (seed 0; GPBoost and CatBoost from the first run, same 57 cells;
      Aurora from the closed-form tables of the first run, same cells but other episodes; the t rule has no run yet)
  tables/tab_diagnostics.tex  coverage at natural size and crossing of the three levels (seed 0; scripts/episodes.py)
  tables/tab_headbackbone.tex  two backbones crossed with two heads, by level (seed 0)
  tables/x_bysize.tex    appendix: mean reduction by support size, including m = 10 (seed 0)

  python scripts/prov_figures.py [--png DIR] [--numbers]      # --numbers prints the numbers quoted in the text
"""
import argparse
import glob
import json
import os
import re

import numpy as np

import episodes as EP
import paperfigs as PF

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "..", "repo")
RUN1 = os.path.join(REPO, "docs", "corrida_2026-11-29")
DIAG = os.path.join(REPO, "results", "diag")
MS = (1, 2, 3, 5)
OURS = "FAM1_BB"
BARS = (("BLUP", "mixed model"), ("TEB", "tempered EB"), ("LightGBM", "LightGBM"), ("Emb-MLP", "embedding network"),
        (OURS, "HSS"))
DS = ("airbnb", "wages", "auimport", "vehicles", "rossmann")


def md_rows(path, start):
    """Rows of the first Markdown table after the line that starts with `start`, as lists of stripped cells."""
    lines = open(path).read().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(start))
    rows = []
    for ln in lines[i + 1:]:
        if ln.startswith("|"):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif rows:
            break
    return rows[0], rows[2:]


def hook(name="airbnb"):
    cov = {}
    head, rows = md_rows(os.path.join(RUN1, "real_summary.md"), "## Coverage of the raw predictions")
    for key in ("MODE_EB", "EB"):
        j = head.index(key)
        for r in rows:
            if r[0] == name:
                cov.setdefault(float(r[1]), {}).setdefault(key, {})[int(r[2])] = float(r[j])
    head, rows = md_rows(os.path.join(RUN1, "real_summary.md"), "## Coverage of FAM after the size offset")
    for r in rows:
        if r[0] == name:
            cov.setdefault(float(r[1]), {}).setdefault("FAM", {})[int(r[2])] = float(r[4])
    for tau in (0.05, 0.5, 0.95):
        head, rows = md_rows(os.path.join(RUN1, "blackbox.md"), f"## {name}, tau = {tau:g}")
        j = head.index("GPB-FL")
        for r in rows:
            cov.setdefault(tau, {}).setdefault("GPB-FL", {})[int(r[0])] = float(r[j].split("/")[0])
    return cov


def run1_blackbox(methods=("GPB-FL", "GPB-TKC", "CatBoost", "LightGBM", "Emb-MLP", "FAM")):
    """rel[(dataset, tau, m)][method]: relative loss (%) with size offsets in the first run (cells of blackbox.md)."""
    out = {}
    for d in DS:
        for tau in (0.05, 0.5, 0.95):
            head, rows = md_rows(os.path.join(RUN1, "blackbox.md"), f"## {d}, tau = {tau:g}")
            for r in rows:
                if int(r[1]) < 200:
                    continue
                for me in methods:
                    v = re.sub(r"\*", "", r[head.index(me)].split("/")[2])
                    out.setdefault((d, tau, int(r[0])), {})[me] = float(v)
    return out


def run1_real():
    """rel[(dataset, tau, m)][method]: relative loss (%) with size offsets in the closed-form tables of the first run
    (real_main.md: every group with at least m + 1 rows, ten episodes each, linear backbones)."""
    out = {}
    path = os.path.join(RUN1, "real_main.md")
    for d in DS:
        for tau in (0.05, 0.5, 0.95):
            head, rows = md_rows(path, f"## {d}, tau = {tau:g}")
            for r in rows:
                rec = out.setdefault((d, tau, int(re.sub(r"\D", "", r[0]))), {})
                for j, me in enumerate(head[2:], 2):
                    try:
                        rec[me] = float(r[j].split("[")[0].replace("*", "").strip())
                    except ValueError:
                        pass
    return out


def best_aurora(real, keys):
    """The version of Aurora with the smaller mean loss over the cells (linear or nearest neighbours)."""
    return min(("AURORA", "AURORA_KNN"), key=lambda me: np.mean([real[k][me] for k in keys if me in real.get(k, {})]))


def seed0():
    """cell[(dataset, tau, m)] = dict(rel={method: relative loss %}, cov={method: coverage after the size offset},
    groups=...)."""
    cell = {}
    for d in ("bb", "bbk"):
        for f in sorted(glob.glob(os.path.join(DIAG, d, "*_seed0.json"))):
            js = json.load(open(f))
            for m, c in js["by_m"].items():
                if c["groups"] < 200:
                    continue
                base = c["loss_size"]["pooled"]
                rec = cell.setdefault((js["name"], float(js["tau"]), int(m)), dict(rel={}, cov={}, groups=c["groups"]))
                for k, v in c["loss_size"].items():
                    rec["rel"].setdefault(k, 100 * (v / base - 1))
                for k, v in c["cov_size"].items():
                    rec["cov"].setdefault(k, v)
    return cell


def by_m(cell, methods, ms=MS, ours=OURS):
    return {me: {m: -float(np.mean([c["rel"][me] for (d, t, mm), c in cell.items()
                                    if mm == m and me in c["rel"] and ours in c["rel"]])) for m in ms}
            for me in methods}


def numbers(cell):
    keys = [k for k in cell if k[2] in MS and OURS in cell[k]["rel"]]
    meths = ("BLUP", "2STEP", "TEB", "LightGBM", "Emb-MLP", "FAM1", OURS, "FAMK_F")
    print(f"seed 0, cells with m in {MS}: {len(keys)}")
    print("mean relative loss:", {me: round(float(np.mean([cell[k]['rel'][me] for k in keys if me in cell[k]['rel']])), 1)
                                  for me in meths})
    for d in DS:
        kk = [k for k in keys if k[0] == d]
        print(f"  {d:9s} cells {len(kk):2d}", {me: round(float(np.mean([cell[k]['rel'][me] for k in kk if me in cell[k]['rel']])), 1)
                                              for me in meths})
    riv = ("BLUP", "2STEP", "TEB", "LightGBM", "Emb-MLP")
    for m in MS:
        kk = [k for k in keys if k[2] == m]
        gap = [cell[k]["rel"][OURS] - min(cell[k]["rel"][r] for r in riv if r in cell[k]["rel"]) for k in kk]
        print(f"  m={m}: ahead of the best rival in {sum(g < 0 for g in gap)}/{len(kk)}, mean gap {np.mean(gap):+.1f}",
              {me: round(float(np.mean([cell[k]['rel'][me] for k in kk if me in cell[k]['rel']])), 1) for me in meths})
    gap = [cell[k]["rel"][OURS] - min(cell[k]["rel"][r] for r in riv if r in cell[k]["rel"]) for k in keys]
    print(f"  all: ahead of the best rival in {sum(g < 0 for g in gap)}/{len(keys)}; within one point in "
          f"{sum(g <= 1 for g in gap)}/{len(keys)}")
    dev = [abs(cell[k]["cov"][OURS] - k[1]) for k in keys]
    print(f"  coverage of {OURS} after the size offset: mean abs deviation {np.mean(dev):.4f}, max {np.max(dev):.4f}")


DS_LABEL = dict(airbnb="Airbnb", wages="Wages", auimport="AUimport", vehicles="Vehicles", rossmann="Rossmann")


def tabular(spec, header, rows):
    out = ["% Written by scripts/prov_figures.py (PROVISIONAL). Do not edit by hand.", "\\begin{tabular}{" + spec + "}",
           "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    out += [r if isinstance(r, str) else " & ".join(r) + " \\\\" for r in rows]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def bold_best(table):
    """table: list of (label, [values or None]). Bold the largest value of each column."""
    ncol = len(table[0][1])
    best = [max(v[j] for _, v in table if v[j] is not None) for j in range(ncol)]
    rows = []
    for lab, v in table:
        cells = ["--" if x is None else (f"\\textbf{{{x:.1f}}}" if abs(x - best[j]) < 0.05 else f"{x:.1f}")
                 for j, x in enumerate(v)]
        rows.append([lab] + cells)
    return rows


LEVELS = (0.05, 0.5, 0.95)


def tab_main8(cell, run1, real1):
    """Rows: the competitors and the method; columns: the three levels, the datasets and all cells. Seed 0, except the
    rows marked with a dagger (first run, same cells) and with a double dagger (closed-form tables of the first run:
    same cells, other episodes). The t rule has not been run with these episodes: empty slots."""
    keys = [k for k in cell if k[2] in MS and OURS in cell[k]["rel"]]
    s2 = lambda k: real1.get(k, {})                                         # noqa: E731

    def col(src, me, sel):
        v = [src(k)[me] for k in keys if sel(k) and me in src(k)]
        return -float(np.mean(v)) if v else None

    s0, s1 = (lambda k: cell[k]["rel"]), (lambda k: run1.get(k, {}))
    sels = [(lambda k, t=t: k[1] == t) for t in LEVELS] + [(lambda k, d=d: k[0] == d) for d in DS] + [lambda k: True]
    blocks = (("Closed-form rules on a linear backbone", (("Mixed model", s0, "BLUP"), ("Two-step rule", s0, "2STEP"), ("Tempered EB", s0, "TEB"),
                                                          ("Aurora$^\\ddagger$", s2, best_aurora(real1, keys)),
                                                          ("$t$ rule$^\\ddagger$", s2, "TRULE"))),
              ("Category as an input", (("GPBoost, linear$^\\dagger$", s1, "GPB-FL"), ("CatBoost$^\\dagger$", s1, "CatBoost"),
                                        ("LightGBM", s0, "LightGBM"), ("Embedding net.", s0, "Emb-MLP"))),
              ("Ours", (("HSS", s0, OURS),)))
    table = [(lab, [col(src, me, sel) for sel in sels]) for _, rows in blocks for lab, src, me in rows]
    cells = bold_best(table)
    rows, i = [], 0
    for head, items in blocks:
        if rows:
            rows.append("\\addlinespace")
        rows.append("\\multicolumn{10}{@{}l}{\\emph{" + head + "}} \\\\")
        for _ in items:
            empty = all(c == "--" for c in cells[i][1:])                    # a method without a run: red slots
            rows.append(["\\quad " + cells[i][0]] + [("\\ph" if empty else c) for c in cells[i][1:]])
            i += 1
    # the method closes the table after a rule, without a header of its own
    i = next(k for k, r in enumerate(rows) if isinstance(r, str) and "\\emph{Ours}" in r)
    rows[i - 1:i + 1] = ["\\midrule"]
    rows[i][0] = rows[i][0].replace("\\quad ", "")
    top = " & \\multicolumn{3}{c}{Level $\\tau$} & \\multicolumn{5}{c}{Dataset} & \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-9}"
    text = tabular("@{}lrrrrrrrrr@{}", ["", "0.05", "0.5", "0.95", "Airbnb", "Wages", "AUimport", "Vehicles", "Rossmann", "All"], rows)
    return text.replace("\\toprule\n", "\\toprule\n" + top + "\n", 1)


# two backbones crossed with two heads: (label of the block, key of the backbone alone, of the shrunken mean on it,
# of the family on it). On the linear backbone the shrunken mean is the two-step rule.
HB = (("boosted trees at level $\\tau$", "TREEQ", "MEAN_TQ", "FAM1_TQ"), ("linear", None, "2STEP", "FAM1"))


def headbackbone_values(cell):
    """vals[key] = [0.05, 0.5, 0.95, tails, all]: mean reduction over the cells of the main text."""
    keys = [k for k in cell if k[2] in MS and OURS in cell[k]["rel"]]
    sels = [(lambda k, t=t: k[1] == t) for t in LEVELS] + [lambda k: k[1] != 0.5, lambda k: True]
    out = {}
    for me in ("TREEQ", "MEAN_TQ", "FAM1_TQ", "2STEP", "FAM1", OURS, "MEAN_T", "FAM1_T", "MEAN_N", "FAM1_N", "BLUP"):
        out[me] = [-float(np.mean([cell[k]["rel"][me] for k in keys if sel(k)])) for sel in sels]
    return out


def tab_headbackbone(cell):
    v = headbackbone_values(cell)
    f = lambda x: [f"{a:.1f}" for a in x]                                   # noqa: E731
    # differences of the printed (rounded) entries, so that the table can be checked by hand
    d = lambda a, b: [f"${round(x, 1) - round(y, 1):+.1f}$" for x, y in zip(v[a], v[b])]   # noqa: E731
    rows = []
    for lab, alone, mean, fam in HB:
        if rows:
            rows.append("\\addlinespace")
        rows.append("\\multicolumn{6}{@{}l}{\\emph{Backbone: " + lab + "}} \\\\")
        if alone:
            rows.append(["\\quad alone"] + f(v[alone]))
        rows.append(["\\quad + shrunken mean"] + f(v[mean]))
        rows.append(["\\quad + family"] + f(v[fam]))
        rows.append(["\\quad head: family $-$ mean"] + d(fam, mean))
    rows.append("\\addlinespace")
    rows.append("\\multicolumn{6}{@{}l}{\\emph{Effect of the backbone: trees $-$ linear}} \\\\")
    rows.append(["\\quad with the shrunken mean"] + d("MEAN_TQ", "2STEP"))
    rows.append(["\\quad with the family"] + d("FAM1_TQ", "FAM1"))
    text = tabular("@{}lrrrrr@{}", ["", "0.05", "0.5", "0.95", "tails", "all"], rows)
    top = " & \\multicolumn{3}{c}{Level $\\tau$} & \\multicolumn{2}{c}{Average} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-6}"
    return text.replace("\\toprule\n", "\\toprule\n" + top + "\n", 1)


def tab_bysize(cell, sizes=(1, 2, 3, 5, 10)):
    """Appendix: mean reduction by support size, including m = 10, where the embedding network is ahead."""
    spec = (("Mixed model", "BLUP"), ("Tempered EB", "TEB"), ("LightGBM", "LightGBM"), ("Embedding network", "Emb-MLP"),
            ("HSS, linear backbones", "FAM1"), ("HSS", OURS))
    table = []
    for lab, me in spec:
        vals = []
        for m in sizes:
            v = [c["rel"][me] for (d, t, mm), c in cell.items() if mm == m and me in c["rel"] and OURS in c["rel"]]
            vals.append(-float(np.mean(v)) if v else None)
        table.append((lab, vals))
    n = [str(sum(1 for (d, t, mm), c in cell.items() if mm == m and OURS in c["rel"])) for m in sizes]
    rows = bold_best(table) + ["\\midrule", ["Cells"] + n]
    return tabular("@{}l" + "r" * len(sizes) + "@{}", ["Support size $m$"] + [str(m) for m in sizes], rows)


DIAG_OTHERS = (("Emb.\\ net.", "Emb-MLP"), ("LightGBM", "LightGBM"), ("CatBoost", "CatBoost"), ("GPBoost", "GPB-FL"))


def diagnostics():
    """Coverage of the family at natural size and crossing of the three levels, from the episodes of seed 0."""
    folder, data = os.path.join(DIAG, "bb"), os.path.join(REPO, "data")
    nat = EP.natural_coverage(folder, data, DS, OURS)
    cross = EP.crossing(folder, DS, [OURS] + [k for _, k in DIAG_OTHERS])
    band = EP.interval(folder, DS, [OURS] + [k for _, k in DIAG_OTHERS])
    return nat, cross, band


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", default=None)
    ap.add_argument("--numbers", action="store_true")
    a = ap.parse_args()
    plt = PF.setup()
    out = os.path.join(ROOT, "figures", "provisional")
    os.makedirs(out, exist_ok=True)
    cov = hook()
    band = json.load(open(os.path.join(ROOT, "figdata", "band_airbnb.json")))      # scripts/band_data.py
    PF.fig_band(plt, band, cov, os.path.join(out, "fig1_hook_prov.pdf"), a.png, ms=MS)
    cell = seed0()
    PF.fig_bars(plt, by_m(cell, [k for k, _ in BARS]), os.path.join(out, "fig_bars_prov.pdf"), a.png, ms=MS,
                methods=BARS, ours=OURS)
    tables = os.path.join(ROOT, "tables")
    real1 = run1_real()
    nat, cross, band = diagnostics()
    for name, text in (("tab_main8.tex", tab_main8(cell, run1_blackbox(), real1)), ("x_bysize.tex", tab_bysize(cell)),
                       ("tab_headbackbone.tex", tab_headbackbone(cell)),
                       ("tab_diagnostics.tex", EP.table(nat, cross, DS, DS_LABEL, OURS, DIAG_OTHERS, mark="PROVISIONAL, seed 0", band=band))):
        open(os.path.join(tables, name), "w").write(text)
    if a.numbers:
        print("hook:", json.dumps(cov, indent=None))
        numbers(cell)
        v = headbackbone_values(cell)
        print("head and backbone [0.05, 0.5, 0.95, tails, all]:")
        for a_, b_, lab in (("FAM1_TQ", "MEAN_TQ", "head on trees at tau"), ("FAM1", "2STEP", "head on linear"),
                            ("FAM1_T", "MEAN_T", "head on trees for the mean"), ("FAM1_N", "MEAN_N", "head on the network"),
                            ("FAM1_TQ", "FAM1", "backbone with the family"), ("MEAN_TQ", "2STEP", "backbone with the mean"),
                            (OURS, "Emb-MLP", None)):
            if lab:
                print("  %-28s" % lab, [round(x - y, 1) for x, y in zip(v[a_], v[b_])])
        print("  trees alone", [round(x, 1) for x in v["TREEQ"]], "| selected backbone + family", [round(x, 1) for x in v[OURS]])
        sm = EP.summary(nat, cross, OURS, band=band)
        print("band between the 0.05 and 0.95 quantiles: share inside", {k: round(x, 3) for k, x in sm["inside"].items()},
              "| narrower than pooled (%)", {k: round(x, 1) for k, x in sm["width"].items()})
        print(f"natural size: |coverage - tau| mean {sm['dev_mean']:.4f}, max {sm['dev_max']:.4f}, on {sm['datasets']} datasets")
        print("crossing (%), mean over datasets:", {k: round(x, 2) for k, x in sm["crossing"].items()})
        keys = [k for k in cell if k[2] in MS and OURS in cell[k]["rel"]]
        for me in ("AURORA", "AURORA_KNN", "BLUP", "2STEP", "TEB"):
            print(f"  first run, closed-form tables, {me}: mean reduction "
                  f"{-np.mean([real1[k][me] for k in keys]):.1f}" + (f" (seed 0, paired episodes: "
                  f"{-np.mean([cell[k]['rel'][me] for k in keys]):.1f})" if me in cell[keys[0]]["rel"] else ""))


if __name__ == "__main__":
    main()
