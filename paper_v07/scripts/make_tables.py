#!/usr/bin/env python3
"""Tabulars of the paper (tables/*.tex) and the numbers quoted in the text (tables/numbers_auto.tex).

  python scripts/make_tables.py
        skeletons: every number that does not exist yet is the red placeholder \\ph

  python scripts/make_tables.py --results /path/to/results [--data /path/to/data]
        filled from the output of the experiments. It reads, when they exist,
            results/tables_v06/cells.json (experiments/aggregate_v06.py)  main tables, raw coverage, black boxes
            results/real_v06/*.json       (experiments/run_real_v06.py)   terciles, trained members, scales, timings
            results/blackbox_v06/*.json   (experiments/run_blackbox_v06.py) coverage with a common offset, timings
            results/oneshot/*.json        (experiments/oneshot_curve.py)
            results/sim_v06/sim.jsonl     (experiments/run_sim_v06.py)    coverage by size in the simulation
            data/*.json                   (experiments/prep_data.py)      description of the datasets
        and falls back to the folders of the v0.5 run (tables/, real/, blackbox/, sim/) when the _v06 ones are
        missing. A cell without data stays a placeholder, so the script can be run on partial results.

  Names of the methods. In the result files FAM is the family of v0.5 (one rule per class of support sizes) and
  FAM1 the family of v0.6 (one rule for all sizes). In the tables of v0.6 the roles are: FAM := FAM1 and
  FAM-size := the FAM of v0.5 (see KEYMAP). With results of the v0.5 run alone, every column of the competitors
  and the FAM-size row are filled, and the columns of FAM stay placeholders until the v0.6 run exists.

  The 8-page version (v0.7). Its method is the family on the backbone selected by the training criterion, FAM1_BB
  in the result files: when that key is present, FAM := FAM1_BB and the family on the linear backbones becomes
  FAM-lin (KEYMAP_BB). Aggregate with `experiments/aggregate_v06.py --ref FAM1_BB`, so that the paired comparisons
  of cells.json are against it. The main table (tab_main8.tex) and the numbers of the text use the cells of the
  black-box episodes with support sizes 1, 2, 3 and 5; tab_main8.tex is written only when such cells exist, so the
  provisional table of scripts/prov_figures.py is not overwritten by a skeleton. Aurora and the t rule are not scored
  on those episodes: their rows come from the cells of the closed-form run (same cells, other episodes) and carry a
  double dagger. tab_diagnostics.tex (coverage at natural size, crossing of the levels; scripts/episodes.py) needs
  the per-episode files results/blackbox_v06/*.npz and the data files data/<dataset>.npz.

  --out DIR writes the tabulars somewhere else (default: the folder tables/ next to main.tex).

Only numpy is needed. tables/tab_gmm.tex is written by scripts/fig_theory.py, not here.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

import episodes as EP

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PH = "\\ph"
TAUS = (0.05, 0.5, 0.95)
SIZES = (1, 2, 3, 5, 10)
SIZES8 = (1, 2, 3, 5)                    # support sizes of the main text
SIM_TAUS = (0.1, 0.5, 0.9, 0.95)
SIM_SIZES = (1, 2, 3, 5, 10, 30)
DESIGNS = ("normal", "skewed_het", "group_scale", "t3", "informative", "informative_strong", "locscale", "het_strong")
DS_ORDER = ("airbnb", "wages", "auimport", "vehicles", "rossmann", "wine", "flights", "airbnb_inside")
DS_LABEL = dict(airbnb="Airbnb", wages="Wages", auimport="AUimport", vehicles="Vehicles", rossmann="Rossmann",
                wine="Wine", flights="Flights", airbnb_inside="Airbnb (NYC)")
CORE = ("airbnb", "wages", "auimport", "vehicles", "rossmann")       # datasets of the skeleton
LABEL = {"OS": "OS", "MODE_EB": "Mode$_{\\rm EB}$", "MODE": "Mode", "EB": "EB", "TEB": "TEB", "BLUP": "BLUP",
         "2STEP": "2-step", "AURORA": "Aurora-L", "AURORA_KNN": "Aurora-kNN", "STACK": "Stack", "FAM_A": "HSS-A",
         "FAM_B": "HSS-B", "FAM": "HSS", "GPB-FL": "GPB-FL", "GPB-TKC": "GPB-TKC", "LightGBM": "LightGBM",
         "CatBoost": "CatBoost", "Emb-add": "Emb-add", "Emb-MLP": "Emb-MLP", "pooled": "Pooled",
         "GBM_OS": "GBM-OS", "TRULE": "$t$ rule", "FAM_SIZE": "HSS-size", "FAM_P": "HSS-p", "FAM_C": "HSS-c",
         "TREE": "Tree", "MEAN_T": "Mean-T", "FAM_T": "HSS-T", "FAM_LIN": "HSS-lin", "TREEQ": "Tree$_\\tau$",
         "MEAN_TQ": "Mean-T$_\\tau$", "FAM_TQ": "HSS-T$_\\tau$", "MLP0": "MLP", "MEAN_N": "Mean-N", "FAM_N": "HSS-N",
         "FAMK_F": "HSS-w", "FAMK_Z": "HSS-w$_z$", "FAMK": "HSS-w$^\\ast$"}
# result key -> key used in the tables of v0.6 (applied when the results are loaded)
KEYMAP = {"FAM": "FAM_SIZE", "FAM_A": "FAMSIZE_A", "FAM_B": "FAMSIZE_B", "FAM1": "FAM", "FAM1_A": "FAM_A",
          "FAM1_B": "FAM_B", "FAM1_P": "FAM_P", "FAM1_C": "FAM_C", "FAM1_T": "FAM_T"}
# the same when the results hold the family on the selected backbone (the method of the 8-page version)
KEYMAP_BB = {"FAM": "FAM_SIZE", "FAM_A": "FAMSIZE_A", "FAM_B": "FAMSIZE_B", "FAM1": "FAM_LIN", "FAM1_A": "FAM_A",
             "FAM1_B": "FAM_B", "FAM1_P": "FAM_P", "FAM1_C": "FAM_C", "FAM1_T": "FAM_T", "FAM1_TQ": "FAM_TQ",
             "FAM1_N": "FAM_N", "FAM1_BB": "FAM"}
MAIN = ("OS", "MODE", "TEB", "BLUP", "2STEP", "AURORA", "AURORA_KNN", "GBM_OS", "TRULE", "FAM")
FULL = ("OS", "MODE_EB", "MODE", "EB", "TEB", "BLUP", "2STEP", "AURORA", "AURORA_KNN", "STACK", "GBM_OS", "TRULE",
        "FAM_SIZE", "FAM")
BB = ("GPB-FL", "GPB-TKC", "LightGBM", "CatBoost", "Emb-add", "Emb-MLP")
BB_PAIRED = ("TEB", "BLUP", "2STEP", "FAM", "FAM_T")
# variants of our own method and methods on another backbone do not count when the best competitor of a cell is found
HIDE = ("FAM_A", "FAM_B", "FAM_P", "FAM_C", "FAM_SIZE", "FAMSIZE_A", "FAMSIZE_B", "TREE", "MEAN_T", "FAM_T", "pooled",
        "FAM_LIN", "TREEQ", "MEAN_TQ", "FAM_TQ", "MLP0", "MEAN_N", "FAM_N", "FAMK_F", "FAMK_Z", "FAMK")
SHORT = dict(auimport="AUimp.", vehicles="Vehic.", rossmann="Rossm.")      # column heads of the main table
BACKBONE = ("FAM", "TREE", "MEAN_T", "FAM_T")
# verified on 29 Nov 2026 from the files of the benchmark repository (rows with a response and a group)
KNOWN = dict(airbnb=dict(rows=49976, groups=39393, median_size=1, share_singletons=0.867, groups_ge2=5227, groups_ge11=86),
             wages=dict(rows=28013, groups=4696, median_size=5, share_singletons=0.118, groups_ge2=4141, groups_ge11=671),
             auimport=dict(rows=125602, groups=4999, median_size=29, share_singletons=0.004, groups_ge2=4980,
                           groups_ge11=4651))


# ------------------------------------------------------------------------------------------ formatting
def ok(x):
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and np.isfinite(x)


def num(x, nd=1, sign=True):
    if not ok(x):
        return PH
    return f"${x:+.{nd}f}$" if sign else f"${x:.{nd}f}$"


def red(x, nd=1):
    """Reduction of the loss over the pooled predictor (%), from a relative loss: the sign is flipped, so that
    higher is better, as in the main text."""
    return PH if not ok(x) else f"${-x:.{nd}f}$"


def integer(x):
    return f"{int(x):,}".replace(",", "{,}") if ok(x) else PH


def bold(s):
    return s if s == PH else "$\\mathbf{" + s.strip("$") + "}$"


def pct(x, nd=0):
    return PH if not ok(x) else (f"$<1$" if 0 < 100 * x < 1 else f"{100 * x:.{nd}f}")


def mean(v):
    v = [x for x in v if ok(x)]
    return float(np.mean(v)) if v else None


def median(v):
    v = [x for x in v if ok(x)]
    return float(np.median(v)) if v else None


def law(tau, m):
    k = min(max(int(np.ceil(tau * m - 1e-12)), 1), m)
    return k / (m + 1.0)


def tabular(spec, header, rows, top=None):
    out = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    if top:
        out += top
    out += [" & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(str(c) for c in r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def write(out, name, text, note=""):
    head = f"% Generated by scripts/make_tables.py{note}. Do not edit by hand.\n"
    with open(os.path.join(out, name), "w") as fh:
        fh.write(head + text)


# ------------------------------------------------------------------------------------------ loading
def load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def has_key(obj, key):
    """True if `key` is a dictionary key anywhere inside obj."""
    if isinstance(obj, dict):
        return key in obj or any(has_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(has_key(v, key) for v in obj)
    return False


def choose_keymap(*objs):
    """Switch to KEYMAP_BB when the results hold the family on the selected backbone (FAM1_BB)."""
    if any(o is not None and has_key(o, "FAM1_BB") for o in objs):
        KEYMAP.clear()
        KEYMAP.update(KEYMAP_BB)
        return True
    return False


def rename(obj, new_run):
    """Result keys -> table keys (KEYMAP), recursively. Without the family of v0.6 in the results (`new_run` false),
    the comparisons against "FAM" refer to the family of v0.5 and are dropped."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not new_run and k in ("vs_fam", "fam_vs_best_teb_blup", "fam_cal_error"):
                continue
            if k == "methods" and isinstance(v, list):
                out[k] = [KEYMAP.get(x, x) for x in v]
            elif k in ("folds", "pick", "v06"):          # fitted parameters: keys are not method names
                out[k] = v
            else:
                out[KEYMAP.get(k, k)] = rename(v, new_run)
        return out
    if isinstance(obj, list):
        return [rename(v, new_run) for v in obj]
    return obj


def pick_folder(res, name):
    """<res>/<name>_v06 if it exists, else <res>/<name>."""
    if not res:
        return None
    new = os.path.join(res, name + "_v06")
    return new if os.path.exists(new) else os.path.join(res, name)


class Results:
    def __init__(self, a):
        res = a.results
        cells = a.cells or (os.path.join(pick_folder(res, "tables"), "cells.json") if res else None)
        js = load_json(cells) if cells else None
        choose_keymap(js)
        self.new_run = has_key(js, "FAM1")
        js = rename(js, self.new_run) if js is not None else None
        self.real = (js or {}).get("real", []) or []
        self.bb = (js or {}).get("blackbox", []) or []
        self.sim = (js or {}).get("sim", []) or []
        self.filled = js is not None
        self.real_runs = self._runs(a.real or pick_folder(res, "real"))
        self.bb_folder = a.blackbox or pick_folder(res, "blackbox")
        self.bb_runs = self._runs(self.bb_folder)
        self.oneshot = {}
        folder = a.oneshot or (os.path.join(res, "oneshot") if res else None)
        for f in sorted(glob.glob(os.path.join(folder, "*.json"))) if folder else []:
            o = load_json(f)
            if o and "shapes" in o:
                self.oneshot[o.get("name", os.path.basename(f)[:-5])] = o
        self.sim_runs = defaultdict(list)
        path = a.sim or (os.path.join(pick_folder(res, "sim"), "sim.jsonl") if res else None)
        if path and os.path.exists(path):
            for line in open(path):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "error" not in r and "methods" in r:
                    r = rename(r, has_key(r, "FAM1"))
                    self.sim_runs[(r["design"], float(r["tau"]))].append(r)
        self.meta = {k: dict(v) for k, v in KNOWN.items()}
        folder = a.data or (os.path.join(os.path.dirname(os.path.abspath(res)), "data") if res else None)
        self.data_folder = folder
        for f in sorted(glob.glob(os.path.join(folder, "*.json"))) if folder else []:
            o = load_json(f)
            if o and "rows" in o and "groups" in o:
                self.meta[o.get("name", os.path.basename(f)[:-5])] = o
        names = {c["name"] for c in self.real} | {c["name"] for c in self.bb} | set(self.oneshot)
        names |= {k[0] for k in self.real_runs} | {k[0] for k in self.bb_runs}
        if self.filled or names:
            self.datasets = [d for d in DS_ORDER if d in names] + sorted(n for n in names if n not in DS_ORDER)
        else:
            self.datasets = list(CORE)
        self.any = bool(self.filled or names or self.sim_runs)

    @staticmethod
    def _runs(folder):
        runs = defaultdict(list)
        for f in sorted(glob.glob(os.path.join(folder, "*.json"))) if folder else []:
            o = load_json(f)
            if o and "by_m" in o and "name" in o:
                choose_keymap(o)
                o = rename(o, has_key(o, "FAM1"))
                runs[(o["name"], float(o["tau"]))].append(o)
        return runs

    def cell(self, cells, name, tau, m):
        for c in cells:
            if c["name"] == name and abs(c["tau"] - tau) < 1e-9 and int(c["m"]) == int(m):
                return c
        return None

    def big(self, cells, name=None, tau=None):
        return [c for c in cells if c.get("big") and (name is None or c["name"] == name)
                and (tau is None or abs(c["tau"] - tau) < 1e-9)]


def label(name):
    return DS_LABEL.get(name, name.replace("_", "\\_"))


def best_of(c, key="rel", pool=None):
    v = [x for k, x in c[key].items() if k not in HIDE and (pool is None or k in pool) and ok(x)]
    return min(v) if v else None


def wins(cells, m, key="vs_fam"):
    """(cells significantly worse than FAM, significantly better, cells with the method)."""
    cs = [c for c in cells if key in c and m in c[key]]
    worse = sum(1 for c in cs if c[key][m][1] > 0)
    better = sum(1 for c in cs if c[key][m][2] < 0)
    return worse, better, len(cs)


# ------------------------------------------------------------------------------------------ main-text tables
def tab_datasets(R):
    rows = []
    for d in R.datasets:
        m = R.meta.get(d, {})
        rows.append([label(d), integer(m.get("rows")), integer(m.get("groups")), pct(m.get("share_singletons")),
                     integer(m.get("groups_ge2")), integer(m.get("groups_ge6")),
                     integer(m.get("p") - 1) if ok(m.get("p")) else PH])
    return tabular("@{}lrrrrrr@{}", ["Dataset", "$N$", "$G$", "$G_1$ (\\%)", "$G_{\\ge2}$", "$G_{\\ge6}$", "Cov."], rows)


def cells8(R):
    """Cells of the main text: black-box episodes, support sizes SIZES8, at least 200 groups, with the family."""
    return [c for c in R.big(R.bb) if int(c["m"]) in SIZES8 and ok(c["rel_size"].get("FAM"))]


def best_gpboost(cells):
    gp = [k for k in ("GPB-FL", "GPB-TKC") if any(ok(c["rel_size"].get(k)) for c in cells)]
    return min(gp, key=lambda k: mean([c["rel_size"].get(k) for c in cells])) if gp else "GPB-FL"


def real_twin(R, c):
    """The cell of the closed-form run with the dataset, level and support size of the black-box cell c."""
    return R.cell(R.real, c["name"], c["tau"], c["m"]) or {}


def best_aurora(R, cells):
    """The version of Aurora with the smaller mean loss over the cells (linear or nearest neighbours)."""
    av = {k: mean([real_twin(R, c).get("rel", {}).get(k) for c in cells]) for k in ("AURORA", "AURORA_KNN")}
    av = {k: v for k, v in av.items() if ok(v)}
    return min(av, key=av.get) if av else "AURORA"


def tab_main8(R):
    """Main table of the 8-page version. Rows: the competitors and the method; columns: the three levels, the
    datasets and all cells. Reduction of the pinball loss over the pooled predictor (%), one offset per size. The
    rows with a double dagger are read from the closed-form run: same cells, other episodes."""
    cells = cells8(R)
    twin = ("Aurora$^\\ddagger$", "$t$ rule$^\\ddagger$")
    names = [d for d in R.datasets if any(c["name"] == d for c in cells)] or list(R.datasets)
    sels = [(lambda c, t=t: abs(c["tau"] - t) < 1e-9) for t in TAUS] + [(lambda c, d=d: c["name"] == d) for d in names]
    sels.append(lambda c: True)
    blocks = (("Closed-form rules on a linear backbone", (("Mixed model", "BLUP"), ("Two-step rule", "2STEP"), ("Tempered EB", "TEB"),
                                                          (twin[0], best_aurora(R, cells)), (twin[1], "TRULE"))),
              ("Category as an input", (("GPBoost, linear", best_gpboost(cells)), ("CatBoost", "CatBoost"), ("LightGBM", "LightGBM"),
                                        ("Embedding net.", "Emb-MLP"))),
              ("Ours", (("HSS", "FAM"),)))
    vals = {}
    for _, items in blocks:
        for lab, k in items:
            src = (lambda c: real_twin(R, c).get("rel", {})) if lab in twin else (lambda c: c["rel_size"])
            v = [mean([src(c).get(k) for c in cells if sel(c)]) for sel in sels]
            vals[(lab, k)] = [-x if ok(x) else None for x in v]
    ncol = len(sels)
    best = [max([v[j] for v in vals.values() if ok(v[j])], default=None) for j in range(ncol)]
    rows = []
    for head, items in blocks:
        if rows:
            rows.append("\\addlinespace")
        rows.append("\\multicolumn{" + str(ncol + 1) + "}{@{}l}{\\emph{" + head + "}} \\\\")
        for lab, k in items:
            tex = [PH if not ok(x) else (f"\\textbf{{{x:.1f}}}" if abs(x - best[j]) < 0.05 else f"{x:.1f}")
                   for j, x in enumerate(vals[(lab, k)])]
            rows.append(["\\quad " + lab] + tex)
    # the method closes the table after a rule, without a header of its own
    i = next(k for k, r in enumerate(rows) if isinstance(r, str) and "\\emph{Ours}" in r)
    rows[i - 1:i + 1] = ["\\midrule"]
    rows[i][0] = rows[i][0].replace("\\quad ", "")
    top = [" & \\multicolumn{3}{c}{Level $\\tau$} & \\multicolumn{" + str(len(names)) + "}{c}{Dataset} & \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-" + str(4 + len(names)) + "}"]
    return tabular("@{}l" + "r" * ncol + "@{}", [""] + [f"{t:g}" for t in TAUS] + [label(d) for d in names] + ["All"], rows, top)


def headbackbone_values(R):
    """vals[key] = [0.05, 0.5, 0.95, tails, all]: mean reduction (%) over the cells of the main text."""
    cells = cells8(R)
    sels = [(lambda c, t=t: abs(c["tau"] - t) < 1e-9) for t in TAUS]
    sels += [lambda c: abs(c["tau"] - 0.5) > 1e-9, lambda c: True]
    out = {}
    for k in ("TREEQ", "MEAN_TQ", "FAM_TQ", "2STEP", "FAM_LIN", "FAM", "Emb-MLP", "BLUP"):
        v = [mean([c["rel_size"].get(k) for c in cells if sel(c)]) for sel in sels]
        out[k] = [-x if ok(x) else None for x in v]
    return out


def tab_headbackbone(R):
    """Two backbones crossed with two heads, by level. On the linear backbone the shrunken mean is the two-step rule."""
    v = headbackbone_values(R)
    f = lambda x: [PH if not ok(a) else f"{a:.1f}" for a in x]                                 # noqa: E731

    def d(a, b):                 # differences of the printed (rounded) entries, so that the table can be checked by hand
        return [PH if not (ok(x) and ok(y)) else f"${round(x, 1) - round(y, 1):+.1f}$" for x, y in zip(v[a], v[b])]

    rows = []
    for lab, alone, mn, fam in (("boosted trees at level $\\tau$", "TREEQ", "MEAN_TQ", "FAM_TQ"), ("linear", None, "2STEP", "FAM_LIN")):
        if rows:
            rows.append("\\addlinespace")
        rows.append("\\multicolumn{6}{@{}l}{\\emph{Backbone: " + lab + "}} \\\\")
        if alone:
            rows.append(["\\quad alone"] + f(v[alone]))
        rows.append(["\\quad + shrunken mean"] + f(v[mn]))
        rows.append(["\\quad + family"] + f(v[fam]))
        rows.append(["\\quad head: family $-$ mean"] + d(fam, mn))
    rows.append("\\addlinespace")
    rows.append("\\multicolumn{6}{@{}l}{\\emph{Effect of the backbone: trees $-$ linear}} \\\\")
    rows.append(["\\quad with the shrunken mean"] + d("MEAN_TQ", "2STEP"))
    rows.append(["\\quad with the family"] + d("FAM_TQ", "FAM_LIN"))
    top = [" & \\multicolumn{3}{c}{Level $\\tau$} & \\multicolumn{2}{c}{Average} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(l){5-6}"]
    return tabular("@{}lrrrrr@{}", ["", "0.05", "0.5", "0.95", "tails", "all"], rows, top)


DIAG_OTHERS = (("Emb.\\ net.", "Emb-MLP"), ("LightGBM", "LightGBM"), ("CatBoost", "CatBoost"), ("GPBoost", "GPB-FL"))


def diagnostics(R):
    """(coverage at natural size, crossing, key of the method in the per-episode files) or None without those files."""
    if not R.bb_folder or not glob.glob(os.path.join(R.bb_folder, "*.npz")):
        return None
    for ours in ("FAM1_BB", "FAM1", "FAM"):
        cross = EP.crossing(R.bb_folder, R.datasets, [ours] + [k for _, k in DIAG_OTHERS], TAUS, SIZES8)
        if any(ours in r for r in cross.values()):
            break
    else:
        return None
    nat = EP.natural_coverage(R.bb_folder, R.data_folder, R.datasets, ours, TAUS, SIZES8)
    band = EP.interval(R.bb_folder, R.datasets, [ours] + [k for _, k in DIAG_OTHERS], "pooled", TAUS, SIZES8)
    return nat, cross, ours, band


def tab_main(R):
    cols = MAIN
    rows = []
    for d in R.datasets:
        for j, tau in enumerate(TAUS):
            cs = R.big(R.real, d, tau)
            vals = [mean([c["rel"].get(m) for c in cs]) for m in cols]
            good = [v for v in vals if ok(v)]
            cells = []
            for v in vals:
                s = red(v)
                cells.append(bold(s) if good and ok(v) and abs(v - min(good)) < 1e-9 else s)
            first = f"\\multirow{{{len(TAUS)}}}{{*}}{{{label(d)}}}" if j == 0 else ""
            rows.append([first, f"{tau:g}", str(len(cs)) if R.filled else PH] + cells)
        rows.append("\\addlinespace")
    rows[-1] = "\\midrule"
    allc = R.big(R.real)
    rows.append(["\\multicolumn{2}{@{}l}{Mean over all cells}", str(len(allc)) if R.filled else PH]
                + [red(mean([c["rel"].get(m) for c in allc])) for m in cols])
    within = []
    for m in cols:
        cs = [c for c in allc if ok(c["rel"].get(m))]
        within.append(f"{sum(c['rel'][m] <= best_of(c) + 1.0 for c in cs)}/{len(cs)}" if cs else PH)
    rows.append(["\\multicolumn{3}{@{}l}{Cells within one point of the best}"] + within)
    w = [wins(allc, m) for m in cols]
    rows.append(["\\multicolumn{3}{@{}l}{Cells significantly worse than HSS}"]
                + [("---" if m == "FAM" else (str(x[0]) if x[2] else PH)) for m, x in zip(cols, w)])
    rows.append(["\\multicolumn{3}{@{}l}{Cells significantly better than HSS}"]
                + [("---" if m == "FAM" else (str(x[1]) if x[2] else PH)) for m, x in zip(cols, w)])
    return tabular("@{}llr" + "r" * len(cols) + "@{}", ["Dataset", "$\\tau$", "Cells"] + [LABEL[m] for m in cols], rows)


def tab_blackbox(R):
    rows = []
    allc = R.big(R.bb)
    for m in BB + BB_PAIRED:
        cov = []
        for size in (1, 3, 10):
            cov.append(mean([c["raw_cov"].get(m) for c in R.bb if abs(c["tau"] - 0.95) < 1e-9 and c["m"] == size]))
        g = mean([c["rel_global"].get(m) for c in allc])
        s = mean([c["rel_size"].get(m) for c in allc])
        w = wins(allc, m)
        wb = "---" if m == "FAM" else (f"{w[0]} / {w[1]}" if w[2] else PH)
        rows.append([LABEL[m]] + [num(v, 2, False) for v in cov] + [num(g), num(s), wb])
        if m == BB[-1]:
            rows.append("\\midrule")
    top = [" & \\multicolumn{3}{c}{Raw coverage, $\\tau=0.95$} & \\multicolumn{2}{c}{Relative loss (\\%)} & \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}"]
    return tabular("@{}lrrrrrc@{}", ["Model", "$m{=}1$", "$m{=}3$", "$m{=}10$", "Common", "By size", "W / B"], rows, top)


def tab_coverage(R):
    rows = []

    def line(name, cs):
        dev = [abs(c["cov"]["FAM"] - c["tau"]) for c in cs if ok(c.get("cov", {}).get("FAM"))]
        return [name, str(len(dev)) if R.filled else PH, num(mean(dev), 3, False),
                num(max(dev) if dev else None, 3, False)]

    for d in R.datasets:
        rows.append(line(label(d), R.big(R.real, d)))
    rows.append("\\midrule")
    rows.append(line("All", R.big(R.real)))
    return tabular("@{}lrrr@{}", ["Dataset", "Cells", "Mean $|$dev.$|$", "Max $|$dev.$|$"], rows)


# ------------------------------------------------------------------------------------------ appendix tables
def tab_real_full(R, d):
    rows = []
    for tau in TAUS:
        for j, m in enumerate(SIZES):
            c = R.cell(R.real, d, tau, m)
            if c is None and R.filled:
                continue
            rel = c["rel"] if c else {}
            good = [rel.get(k) for k in FULL if ok(rel.get(k))]
            cells = []
            for k in FULL:
                s = num(rel.get(k))
                if good and ok(rel.get(k)) and abs(rel[k] - min(good)) < 1e-9:
                    s = bold(s)
                if k == "FAM":
                    s += " {\\scriptsize[" + (f"{c['lo'][k]:+.1f}, {c['hi'][k]:+.1f}" if c and ok(c["lo"].get(k)) else
                                               f"{PH}, {PH}") + "]}"
                cells.append(s)
            groups = (integer(c["groups"]) + ("" if c.get("big") else "$^\\ast$")) if c else PH
            rows.append([f"{tau:g}" if j == 0 else "", str(m), groups] + cells)
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    return tabular("@{}llr" + "r" * len(FULL) + "@{}", ["$\\tau$", "$m$", "Groups"] + [LABEL[k] for k in FULL], rows)


def tab_rawcov(R, tau):
    closed = ("OS", "MODE_EB", "EB", "TEB", "BLUP", "2STEP")
    rows = []
    for d in R.datasets:
        first = True
        for m in SIZES:
            c, b = R.cell(R.real, d, tau, m), R.cell(R.bb, d, tau, m)
            if c is None and b is None and R.filled:
                continue
            rows.append([label(d) if first else "", str(m), f"${law(tau, m):.3f}$"]
                        + [num((c or {}).get("raw_cov", {}).get(k), 3, False) for k in closed]
                        + [num((b or {}).get("raw_cov", {}).get(k), 3, False) for k in BB])
            first = False
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    return tabular("@{}llr" + "r" * (len(closed) + len(BB)) + "@{}",
                   ["Dataset", "$m$", "$k/(m{+}1)$"] + [LABEL[k] for k in closed + BB], rows)


def tab_bb_size(R, tau):
    cols = BB + BB_PAIRED
    rows = []
    for d in R.datasets:
        first = True
        for m in SIZES:
            c = R.cell(R.bb, d, tau, m)
            if c is None and R.filled:
                continue
            rel = c["rel_size"] if c else {}
            good = [rel.get(k) for k in cols if ok(rel.get(k))]
            cells = [bold(red(rel.get(k))) if good and ok(rel.get(k)) and abs(rel[k] - min(good)) < 1e-9
                     else red(rel.get(k)) for k in cols]
            groups = (integer(c["groups"]) + ("" if c.get("big") else "$^\\ast$")) if c else PH
            rows.append([label(d) if first else "", str(m), groups] + cells)
            first = False
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    return tabular("@{}llr" + "r" * len(cols) + "@{}", ["Dataset", "$m$", "Groups"] + [LABEL[k] for k in cols], rows)


def tab_bb_globalcov(R, tau=0.95):
    cols = BB + ("FAM",)
    rows = []
    for d in R.datasets:
        runs = R.bb_runs.get((d, tau), [])
        first = True
        for m in SIZES:
            vals = [mean([r["by_m"].get(str(m), {}).get("cov_global", {}).get(k) for r in runs]) for k in cols]
            if R.any and not any(ok(v) for v in vals) and runs:
                continue
            rows.append([label(d) if first else "", str(m)] + [num(v, 3, False) for v in vals])
            first = False
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    return tabular("@{}ll" + "r" * len(cols) + "@{}", ["Dataset", "$m$"] + [LABEL[k] for k in cols], rows)


def tab_tercile(R, m=1):
    cols = ("OS", "BLUP", "TEB", "FAM")
    rows = []
    for d in R.datasets:
        for j, tau in enumerate((0.05, 0.95)):
            runs = R.real_runs.get((d, tau), [])
            cells = []
            for k in cols:
                t = [r["by_m"].get(str(m), {}).get("cov_by_tercile", {}).get(k) for r in runs]
                t = [x for x in t if x]
                v = [mean([x[i] for x in t]) for i in range(3)] if t else [None] * 3
                cells.append(" / ".join(num(x, 2, False) for x in v))
            rows.append([label(d) if j == 0 else "", f"{tau:g}"] + cells)
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    return tabular("@{}ll" + "c" * len(cols) + "@{}", ["Dataset", "$\\tau$"] + [LABEL[k] for k in cols], rows)


def fold_infos(R, d=None, tau=None):
    out = []
    for (name, t), runs in R.real_runs.items():
        if (d is None or name == d) and (tau is None or abs(t - tau) < 1e-9):
            for r in runs:
                out += r.get("folds", [])
    return out


def trained_member(info):
    """Description of the member of FAM chosen in one fold (teb.family_one.OneRule.describe), or None."""
    v = info.get("v06") or {}
    return v.get("fam1_a" if v.get("pick1") == "A" else "fam1_b")


def tab_backbone(R):
    """The family as a head on a linear and on a tree backbone, by dataset (mean over levels and support sizes)."""
    rows = []
    bbest = []
    allv = defaultdict(list)
    for d in R.datasets:
        cs = R.big(R.real, d)
        vals = [mean([c["rel"].get(k) for c in cs]) for k in BACKBONE]
        bb = R.big(R.bb, d)
        per_model = [mean([c["rel_size"].get(k) for c in bb]) for k in BB]
        good_bb = [v for v in per_model if ok(v)]
        best_bb = min(good_bb) if good_bb else None
        for k, v in zip(BACKBONE, vals):
            allv[k].append(v)
        bbest.append(best_bb)
        good = [v for v in vals + [best_bb] if ok(v)]
        cells = [bold(red(v)) if good and ok(v) and abs(v - min(good)) < 1e-9 else red(v) for v in vals + [best_bb]]
        rows.append([label(d), str(len(cs)) if R.filled else PH] + cells)
    rows.append("\\midrule")
    rows.append(["Mean", ""] + [red(mean(allv[k])) for k in BACKBONE] + [red(mean(bbest))])
    top = [" & & Linear & \\multicolumn{3}{c}{Tree backbone, head:} & Best \\\\", "\\cmidrule(lr){4-6}"]
    return tabular("@{}lrrrrrr@{}", ["Dataset", "Cells", "HSS", "none", "mean", "HSS", "black box$^\\dagger$"], rows, top)


def tab_ablation(R):
    allc = R.big(R.real)
    rows = []
    for m in ("FAM", "FAM_P", "FAM_C", "FAM_SIZE", "FAM_A", "FAM_B", "STACK", "AURORA", "AURORA_KNN", "GBM_OS", "TRULE",
              "TEB"):
        cs = [c for c in allc if ok(c["rel"].get(m))]
        both = [c for c in cs if ok(c["rel"].get("FAM"))]             # cells with the method and with FAM
        within = f"{sum(c['rel'][m] <= c['rel']['FAM'] + 1.0 for c in both)}/{len(both)}" if both else PH
        w = wins(allc, m)
        rows.append([LABEL[m], red(mean([c["rel"][m] for c in cs])), "---" if m == "FAM" else within,
                     "---" if m == "FAM" else (f"{w[0]} / {w[1]}" if w[2] else PH)])
        if m in ("FAM", "FAM_B"):
            rows.append("\\addlinespace")
    a = tabular("@{}lrcc@{}", ["Method", "Mean reduction (\\%)", "Within 1 pt of HSS", "W / B vs HSS"], rows)
    rows = []
    for d in R.datasets:
        cells = []
        for tau in TAUS:
            infos = [i for i in fold_infos(R, d, tau) if (i.get("v06") or {}).get("pick1")]
            sa = mean([1.0 if i["v06"]["pick1"] == "A" else 0.0 for i in infos])
            sp = mean([1.0 if (trained_member(i) or {}).get("kind") == "posterior" else 0.0 for i in infos])
            cells.append(f"{pct(sa)} / {pct(sp)}")
        rows.append([label(d)] + cells)
    b = tabular("@{}l" + "c" * len(TAUS) + "@{}", ["Dataset"] + [f"$\\tau={t:g}$" for t in TAUS], rows)
    return a, b


def tab_scale(R):
    rows = []
    for d in R.datasets:
        for j, tau in enumerate(TAUS):
            infos = fold_infos(R, d, tau)
            kap = median([np.sqrt(i["s2"]) / i["sigma"] for i in infos if ok(i.get("s2")) and ok(i.get("sigma")) and i["sigma"] > 0])
            c = median([i.get("c_teb") for i in infos])
            cells = [num(kap, 1, False), num((1 - tau) * kap if ok(kap) else None, 2, False), num(c, 2, False),
                     num(kap / c if ok(kap) and ok(c) and c > 0 else None, 1, False)]
            mem = [m for m in (trained_member(i) for i in infos) if m and m.get("kind") == "posterior" and len(m.get("theta", [])) == 4]
            cells += [num(median([m["theta"][0] for m in mem]), 2, False), num(median([m["theta"][1] for m in mem]), 2),
                      num(median([float(np.exp(m["theta"][2])) for m in mem]), 2, False),
                      num(median([float(np.exp(m["theta"][3])) for m in mem]), 1, False)]
            rows.append([label(d) if j == 0 else "", f"{tau:g}"] + cells)
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    top = [" & & \\multicolumn{2}{c}{Marginal likelihood} & \\multicolumn{2}{c}{TEB} & \\multicolumn{4}{c}{Trained member of FAM} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-10}"]
    return tabular("@{}llrrrrrrrr@{}", ["Dataset", "$\\tau$", "$\\hat\\kappa$", "$(1-\\tau)\\hat\\kappa$", "$\\hat t$",
                                        "$\\hat\\kappa/\\hat t$", "$\\hat p$", "$\\hat c$", "$\\hat s$", "$\\hat\\kappa$"], rows, top)


def tab_oneshot(R):
    rows = []
    for d in R.datasets:
        o = R.oneshot.get(d, {})
        for j, tau in enumerate(TAUS):
            s = (o.get("shapes") or {}).get(f"{tau:g}", {})
            rel = lambda k: 100 * (s[k] / s["pooled"] - 1) if ok(s.get(k)) and ok(s.get("pooled")) and s["pooled"] > 0 else None
            rows.append([label(d) if j == 0 else "", f"{tau:g}", num(s.get("slope"), 2, False),
                         num(s.get("slope_below"), 2), num(s.get("slope_above"), 2), num(rel("order_statistic")),
                         num(rel("line")), num(rel("two_slopes")), num(rel("clipped_identity"))])
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    top = [" & & \\multicolumn{3}{c}{Slope of $Q_\\tau(r_2\\mid r_1)$} & \\multicolumn{4}{c}{Loss relative to the pooled predictor (\\%)} \\\\",
           "\\cmidrule(lr){3-5}\\cmidrule(lr){6-9}"]
    return tabular("@{}llrrrrrrr@{}", ["Dataset", "$\\tau$", "Line", "Below med.", "Above med.", "Identity", "Line",
                                       "Two slopes", "Clipped identity"], rows, top)


def tab_influence():
    rows = []
    for tau in (0.95, 0.5):
        for n in (3, 5, 10):
            for c in (1, 4):
                rows.append([f"{tau:g}", str(n), str(c), PH, PH, PH, PH])
        rows.append("\\addlinespace")
    rows = rows[:-1]
    return tabular("@{}lllrrrr@{}", ["$\\tau$", "$n$", "Temperature", "Total", "Largest", "Second largest", "Others"], rows)


def tab_sim(R):
    cols = ("OS", "MODE", "TEB", "BLUP", "2STEP", "TRULE", "FAM_SIZE", "FAM")
    by = {(s["design"], float(s["tau"])): s for s in R.sim}
    rows = []
    for d in DESIGNS:
        for j, tau in enumerate(SIM_TAUS):
            s = by.get((d, tau))
            if s is None and R.sim:
                continue
            mu, se = (s or {}).get("mean", {}), (s or {}).get("se", {})
            good = [mu.get(k) for k in cols if ok(mu.get(k))]
            cells = []
            for k in cols:
                t = num(mu.get(k), 2, False)
                if good and ok(mu.get(k)) and abs(mu[k] - min(good)) < 1e-12:
                    t = bold(t)
                cells.append(t + (f" {{\\scriptsize({se[k]:.2f})}}" if ok(se.get(k)) else ""))
            rows.append(["\\texttt{" + d.replace("_", "\\_") + "}" if j == 0 else "", f"{tau:g}"] + cells
                        + [num((s or {}).get("fam_vs_best_teb_blup"), 0), num((s or {}).get("fam_cal_error"), 3, False)])
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    return tabular("@{}ll" + "r" * len(cols) + "rr@{}", ["Design", "$\\tau$"] + [LABEL[k] for k in cols]
                   + ["HSS vs best (\\%)", "Cal.\\ error"], rows)


def tab_simcov(R):
    rows = []
    for d in DESIGNS:
        for j, tau in enumerate(SIM_TAUS):
            runs = R.sim_runs.get((d, tau), [])
            if not runs and R.sim_runs:
                continue
            vals = [mean([r["methods"].get("FAM", {}).get("cov_by", {}).get(str(n)) for r in runs]) for n in SIM_SIZES]
            rows.append(["\\texttt{" + d.replace("_", "\\_") + "}" if j == 0 else "", f"{tau:g}"]
                        + [num(v, 3, False) for v in vals])
        rows.append("\\addlinespace")
    rows = rows[:-1] if rows else rows
    return tabular("@{}ll" + "r" * len(SIM_SIZES) + "@{}", ["Design", "$\\tau$"] + [f"$n={n}$" for n in SIM_SIZES], rows)


def tab_timing(R):
    rows = []
    for d in R.datasets:
        closed = median([r.get("seconds") for (n, _), rs in R.real_runs.items() if n == d for r in rs])
        cells = [num(closed / 60 if ok(closed) else None, 1, False)]
        for k in BB:
            cells.append(num(mean([r.get("fit_seconds", {}).get(k) for (n, _), rs in R.bb_runs.items() if n == d
                                   for r in rs]), 0, False))
        rows.append([label(d)] + cells)
    top = [" & Closed form & \\multicolumn{" + str(len(BB)) + "}{c}{One fit of a black-box model (seconds)} \\\\",
           "\\cmidrule(lr){3-" + str(2 + len(BB)) + "}"]
    return tabular("@{}lr" + "r" * len(BB) + "@{}", ["Dataset", "(minutes)"] + [LABEL[k] for k in BB], rows, top)


# ------------------------------------------------------------------------------------------ numbers in the text
def numbers(R):
    """Macros of numbers.tex that the results can fill (the blocks "hook" and "experiments")."""
    if not R.filled:
        return None
    out = {}

    def put(name, value):
        if value is not None:
            out[name] = value

    def whole(v):
        return f"{v:.0f}" if ok(v) else None

    # hook: raw coverage on Airbnb, in percent
    for tau, tag in ((0.95, "NumHookGPB"), (0.05, "NumHookGPBLow")):
        v = (R.cell(R.bb, "airbnb", tau, 1) or {}).get("raw_cov", {}).get("GPB-FL")
        put(tag, whole(100 * v) if ok(v) else None)
    for m, word in ((1, "One"), (2, "Two"), (3, "Three")):
        v = (R.cell(R.real, "airbnb", 0.95, m) or {}).get("raw_cov", {}).get("MODE_EB")
        put(f"NumHookMode{word}", whole(100 * v) if ok(v) else None)
    for m, word in ((2, "Two"), (3, "Three"), (5, "Five")):
        v = [c["raw_cov"].get("GPB-FL") for c in R.big(R.bb) if abs(c["tau"] - 0.95) < 1e-9 and int(c["m"]) == m]
        v = [x for x in v if ok(x)]
        put(f"RawGpb{word}", f"${min(v):.2f}$--${max(v):.2f}$" if v else None)
    v = [c["raw_cov"].get("Emb-MLP") for c in R.big(R.bb) if abs(c["tau"] - 0.95) < 1e-9 and int(c["m"]) == 1]
    v = [x for x in v if ok(x)]
    put("RawEmbOne", f"${min(v):.2f}$--${max(v):.2f}$" if v else None)
    # accuracy on the cells of the main text
    c8 = cells8(R)
    if c8:
        small = [c for c in c8 if int(c["m"]) <= 3]
        one = [c for c in c8 if int(c["m"]) == 1]

        def red(key, cs=c8):
            v = mean([c["rel_size"].get(key) for c in cs])
            return -v if ok(v) else None

        def ahead(cs):
            n = 0
            for c in cs:
                riv = [v for k, v in c["rel_size"].items() if k != "FAM" and k not in HIDE and ok(v)]
                n += bool(riv) and c["rel_size"]["FAM"] < min(riv)
            return str(n)

        put("NumCells", str(len(c8)))
        put("NumCellsSmall", str(len(small)))
        for key, tag in (("FAM", "Fam"), ("Emb-MLP", "Emb"), ("TEB", "Teb"), ("LightGBM", "Lgb"),
                         (best_gpboost(c8), "Gpb")):
            put(f"{tag}Mean", whole(red(key)))
        twin = lambda key, cs=c8: mean([real_twin(R, c).get("rel", {}).get(key) for c in cs])      # noqa: E731
        aur = twin(best_aurora(R, c8))
        put("AurMean", whole(-aur) if ok(aur) else None)
        gaps = [abs(twin(k) - mean([c["rel_size"].get(k) for c in c8])) for k in ("BLUP", "2STEP", "TEB")
                if ok(twin(k)) and ok(mean([c["rel_size"].get(k) for c in c8]))]
        put("ProtoGap", f"{max(gaps):.1f}" if gaps else None)
        put("FamOne", whole(red("FAM", one)))
        put("EmbOne", whole(red("Emb-MLP", one)))
        put("FamAhead", ahead(c8))
        put("FamAheadSmall", ahead(small))
        dev = [abs(c["cov_size"]["FAM"] - c["tau"]) for c in c8 if ok((c.get("cov_size") or {}).get("FAM"))]
        put("CovMeanDev", f"{np.mean(dev):.3f}" if dev else None)
        # head and backbone: the differences quoted in the text, from the values of tab_headbackbone
        hb = headbackbone_values(R)
        pt = lambda a, b, j: whole(hb[a][j] - hb[b][j]) if ok(hb[a][j]) and ok(hb[b][j]) else None    # noqa: E731
        put("BackboneAlone", whole(hb["TREEQ"][4]))
        for j, word in ((0, "Low"), (1, "Mid"), (2, "High"), (3, "Tails"), (4, "All")):
            put(f"HeadGain{word}", pt("FAM_TQ", "MEAN_TQ", j))
            put(f"BackGain{word}", pt("FAM_TQ", "FAM_LIN", j))
        for j, word in ((0, "Low"), (1, "Mid"), (2, "High")):
            put(f"EmbGain{word}", pt("FAM", "Emb-MLP", j))
        put("LevelGapAll", pt("2STEP", "BLUP", 4))          # two-step rule minus mixed model: the level of the linear fit
        put("LevelGapTails", pt("2STEP", "BLUP", 3))
    # coverage at natural size and crossing of the three levels, from the per-episode files
    dg = diagnostics(R)
    if dg:
        sm = EP.summary(dg[0], dg[1], dg[2], band=dg[3])
        put("BandCov", f"{sm['inside'][dg[2]]:.2f}" if dg[2] in sm["inside"] else None)
        for key, tag in ((dg[2], "BandFam"), ("Emb-MLP", "BandEmb")):
            put(tag, f"{sm['width'][key]:.0f}" if key in sm["width"] else None)
        put("NatCovDev", f"{sm['dev_mean']:.3f}" if ok(sm["dev_mean"]) else None)
        put("NatCovMax", f"{sm['dev_max']:.3f}" if ok(sm["dev_max"]) else None)
        for key, tag in ((dg[2], "CrossFam"), ("Emb-MLP", "CrossEmb"), ("LightGBM", "CrossLgb")):
            put(tag, f"{sm['crossing'][key]:.1f}" if key in sm["crossing"] else None)
    # simulation: the family against the better of TEB and BLUP, in % of its excess loss
    gap = []
    for srow in R.sim:
        mu = srow.get("mean") or {}
        if all(ok(mu.get(k)) for k in ("FAM", "TEB", "BLUP")):
            gap.append(100 * (mu["FAM"] / min(mu["TEB"], mu["BLUP"]) - 1))
    if gap:
        put("SimWithin", whole(max(max(gap), 0)))
        put("SimAhead", whole(max(-min(gap), 0)))
    return "".join(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", help="the folder results/ written by run_all.sh")
    ap.add_argument("--data", help="folder with the <dataset>.json files written by prep_data.py")
    ap.add_argument("--cells", help="cells.json (default: <results>/tables/cells.json)")
    ap.add_argument("--real", help="folder of run_real.py (default: <results>/real)")
    ap.add_argument("--blackbox", help="folder of run_blackbox.py (default: <results>/blackbox)")
    ap.add_argument("--oneshot", help="folder of oneshot_curve.py (default: <results>/oneshot)")
    ap.add_argument("--sim", help="sim.jsonl (default: <results>/sim/sim.jsonl)")
    ap.add_argument("--out", default=os.path.join(ROOT, "tables"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = Results(a)
    note = " from results" if R.any else " (skeleton: no results yet)"
    write(a.out, "tab_datasets.tex", tab_datasets(R), note)
    write(a.out, "tab_main.tex", tab_main(R), note)
    if cells8(R):                       # never a skeleton: the provisional table of prov_figures.py stays until then
        write(a.out, "tab_main8.tex", tab_main8(R), note)
        write(a.out, "tab_headbackbone.tex", tab_headbackbone(R), note)
    dg = diagnostics(R)                 # never a skeleton either: it needs the per-episode files
    if dg:
        write(a.out, "tab_diagnostics.tex", EP.table(dg[0], dg[1], R.datasets, DS_LABEL, dg[2], DIAG_OTHERS, band=dg[3]), note)
    write(a.out, "tab_blackbox.tex", tab_blackbox(R), note)
    write(a.out, "tab_coverage.tex", tab_coverage(R), note)
    write(a.out, "tab_backbone.tex", tab_backbone(R), note)
    for d in R.datasets:
        write(a.out, f"tab_real_{d}.tex", tab_real_full(R, d), note)
    for tau in TAUS:
        tag = f"{tau:g}".replace(".", "")
        write(a.out, f"tab_rawcov_{tag}.tex", tab_rawcov(R, tau), note)
        write(a.out, f"tab_bb_size_{tag}.tex", tab_bb_size(R, tau), note)
    write(a.out, "tab_bb_globalcov.tex", tab_bb_globalcov(R), note)
    write(a.out, "tab_tercile.tex", tab_tercile(R), note)
    abl_a, abl_b = tab_ablation(R)
    write(a.out, "tab_ablation_a.tex", abl_a, note)
    write(a.out, "tab_ablation_b.tex", abl_b, note)
    write(a.out, "tab_scale.tex", tab_scale(R), note)
    write(a.out, "tab_oneshot.tex", tab_oneshot(R), note)
    if not os.path.exists(os.path.join(a.out, "tab_influence.tex")) or not R.any:
        write(a.out, "tab_influence.tex", tab_influence(), " (skeleton: fill by hand from theory_checks.py, block T3)")
    write(a.out, "tab_sim.tex", tab_sim(R), note)
    write(a.out, "tab_simcov.tex", tab_simcov(R), note)
    write(a.out, "tab_timing.tex", tab_timing(R), note)
    # one file that inputs the per-dataset tables, so that main.tex does not depend on the list of datasets
    blocks = []
    for d in R.datasets:
        blocks.append("\\begin{table}[H]\n\\centering\n\\caption{" + label(d) + ": pinball loss relative to the pooled "
                      "predictor (\\%) by level and support size, every method with one conformal offset per support "
                      "size. Brackets: 95\\% bootstrap interval over groups. $^\\ast$: fewer than 200 groups.}"
                      f"\\label{{tab:real-{d}}}\n\\scriptsize\n\\setlength{{\\tabcolsep}}{{3pt}}\n"
                      f"\\input{{tables/tab_real_{d}}}\n\\end{{table}}\n")
    write(a.out, "all_real.tex", "\n".join(blocks), note)
    nums = numbers(R)
    path = os.path.join(a.out, "numbers_auto.tex")
    if nums:
        write(a.out, "numbers_auto.tex", nums, note)
    elif os.path.exists(path) and not R.any:
        os.remove(path)
    print(f"tables written to {a.out} ({'filled where results exist' if R.any else 'skeletons'}); datasets: "
          f"{', '.join(R.datasets)}")


if __name__ == "__main__":
    main()
