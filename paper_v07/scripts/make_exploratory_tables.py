"""Tables of the exploratory runs of 29 November 2026, for the appendices of v0.6.

These runs are the evidence behind three choices of v0.6 (one parameter vector for all support sizes, the search over
the shape, the family as a head on a learned backbone). They are NOT the final experiments: one or two fold
assignments, a fixed part of our own, no black-box model that sees the category. Every table written here is shown in
the paper inside \\provblock{...} (orange, counted as provisional) and must be replaced by the output of the final code.

Input : <exploration>/resultados/   (default: ../v0.5/exploracion_v06/resultados next to the v0.6 folder)
Output: tables/x_*.tex              (tabulars only, as every other file of tables/)

    python scripts/make_exploratory_tables.py [--exploration DIR]
"""
import argparse
import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TAB = os.path.join(ROOT, "tables")

DESIGN = collections.OrderedDict(
    gauss="Gaussian mixed model", ald="ALD errors (shape $0.9$)", nig="Conjugate location--scale",
    indep_ls="Independent location and scale", locscale="Location--scale, contaminated", t3="$t_3$ errors",
    skew="Skewed errors (Gamma)", skewprior="Skewed group effects (exponential)")
DATASET = collections.OrderedDict(airbnb="Airbnb", wages="Wages", auimport="AUimport")


def write(name, lines):
    path = os.path.join(TAB, name)
    with open(path, "w") as fh:
        fh.write("% written by scripts/make_exploratory_tables.py (exploratory runs of 29 Nov 2026); do not edit\n")
        fh.write("\n".join(lines) + "\n")
    print("wrote", os.path.relpath(path, ROOT))


def jsonl(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


# ------------------------------------------------------------------------------------------ population level
def popapprox(res):
    old = {(r["design"], r["tau"], r["m"]): r for r in jsonl(os.path.join(res, "e1.jsonl"))}
    new = {(r["design"], r["tau"], r["m"]): r for r in jsonl(os.path.join(res, "e1b.jsonl"))}
    if not new:
        return

    def exc(r, key):
        return 100 * (r["risk"][key] / min(r["risk"].values()) - 1)

    def by_train(r, kinds):
        k = min(kinds, key=lambda x: r["train"][x])
        return 100 * (r["risk"][k] / min(r["risk"].values()) - 1)

    cols = ("OS", "Mean", "Family, local search", "Family", "$t$ rule", "Family $+$ $t$", "GBM")
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for key, r in new.items():
        v = {"OS": exc(r, "os"), "Mean": exc(r, "lin"), "Family": by_train(r, ("fam3", "fam4", "lin")),
             "$t$ rule": exc(r, "t"), "Family $+$ $t$": by_train(r, ("fam3", "fam4", "lin", "t")), "GBM": exc(r, "lgb_big")}
        if key in old:
            v["Family, local search"] = exc(old[key], "fam3+lin")
        for c, x in v.items():
            agg[key[0]][c].append(x)
    lines = [r"\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", r"\toprule", "Design & " + " & ".join(cols) + r" \\", r"\midrule"]
    for d, lab in DESIGN.items():
        if d in agg:
            lines.append(lab + " & " + " & ".join(
                f"{max(agg[d][c]):.2f} ({sum(agg[d][c]) / len(agg[d][c]):.2f})" if agg[d][c] else "" for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("x_popapprox.tex", lines)


def hull(res):
    path = os.path.join(res, "v_hull_m1.txt")
    if not os.path.exists(path):
        return
    label = {"laplace prior": r"Laplace effects, normal errors ($1\to$ low $\to1$)",
             "exponential prior": r"Exponential effects, normal errors ($0\to1$)",
             "laplace errors": r"Normal effects, Laplace errors (low $\to$ high $\to$ low)",
             "conjugate location-scale": "Conjugate location--scale (hyperbola)"}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Design (slope of the Bayes rule) & $\tau$ & Line & Family & $t$ rule & Shape-constrained & Free slopes \\", r"\midrule"]
    last = None
    for row in open(path).read().splitlines()[2:]:
        if "|" not in row:
            continue
        left, right = row.split("|")
        name = next(v for k, v in label.items() if left.strip().startswith(k))
        tau = left.split()[-1]
        vals = right.split()
        lines.append((name if name != last else "") + f" & ${tau}$ & " + " & ".join(vals) + r" \\")
        last = name
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("x_hull.tex", lines)


# ------------------------------------------------------------------------------------------ benchmark files
def load(res, prefix):
    out = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(res, prefix + "_*_s*.json"))):
        d = json.load(open(f))
        out[d["dataset"]].append(d)
    return out


def rel(runs, key, method):
    vals = []
    for r in runs:
        c = r["cells"].get(key, {})
        base = "gls:pooled" if "gls:pooled" in c else "pooled"
        if method in c:
            vals.append(100 * (c[method]["loss"] / c[base]["loss"] - 1))
    return sum(vals) / len(vals) if vals else None


def load_merged(res, prefixes, seed=0):
    """One run per dataset with the methods of several scripts that share folds, episodes and split halves
    (e4, e4b, e4c with the same seed): the cells are merged when their pooled losses coincide."""
    out = {}
    for ds in DATASET:
        cells = {}
        for pre in prefixes:
            path = os.path.join(res, f"{pre}_{ds}_s{seed}.json")
            if not os.path.exists(path):
                continue
            for key, c in json.load(open(path))["cells"].items():
                if key in cells and abs(cells[key]["pooled"]["loss"] - c["pooled"]["loss"]) > 1e-9 * abs(c["pooled"]["loss"]):
                    raise ValueError(f"{pre} {ds} {key}: different episodes, cannot merge")
                cells.setdefault(key, {}).update(c)
        if cells:
            out[ds] = [dict(dataset=ds, cells=cells)]
    return out


def real(res, prefix, methods, head, name, top=None):
    """Rows: dataset x level, mean over the support sizes; bottom lines computed over the cells (dataset, level, m)."""
    data = load_merged(res, prefix) if isinstance(prefix, (tuple, list)) else load(res, prefix)
    if not data:
        return None
    lines = [r"\begin{tabular}{@{}llc" + "r" * len(methods) + "@{}}", r"\toprule"]
    if top:
        lines.append(top)
    lines += [r"Dataset & $\tau$ & Sizes & " + " & ".join(head) + r" \\", r"\midrule"]
    dist = collections.defaultdict(list)
    ncell = 0
    for ds, lab in DATASET.items():
        if ds not in data:
            continue
        runs = data[ds]
        keys = sorted({k for r in runs for k in r["cells"]}, key=lambda s: (float(s.split("|")[0]), int(s.split("|")[1])))
        for i, tau in enumerate(sorted({k.split("|")[0] for k in keys}, key=float)):
            ks = [k for k in keys if k.split("|")[0] == tau]
            rows = [[rel(runs, k, me) for me in methods] for k in ks]
            for row in rows:
                best = min(v for v in row if v is not None)
                ncell += 1
                for me, v in zip(methods, row):
                    if v is not None:
                        dist[me].append(v - best)
            means = [sum(r[j] for r in rows) / len(rows) if all(r[j] is not None for r in rows) else None
                     for j in range(len(methods))]
            best = min(v for v in means if v is not None)
            ms = [int(k.split("|")[1]) for k in ks]
            cells = ["" if v is None else ((r"\textbf{%+.1f}" if v <= best + 0.05 else "%+.1f") % v) for v in means]
            lines.append((lab if i == 0 else "") + f" & ${tau}$ & {min(ms)}--{max(ms)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\midrule"
    lines += [r"\multicolumn{3}{@{}l}{Mean distance to the best rule of the cell} & "
              + " & ".join(f"{sum(dist[me]) / len(dist[me]):.2f}" if dist[me] else "" for me in methods) + r" \\",
              r"\multicolumn{3}{@{}l}{Cells within $0.5$ of the best} & "
              + " & ".join(f"{sum(x <= 0.5 for x in dist[me])}/{len(dist[me])}" if dist[me] else "" for me in methods) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    write(name, lines)
    return {me: (sum(x <= 0.5 for x in dist[me]), len(dist[me]), sum(dist[me]) / len(dist[me])) for me in methods if dist[me]}


# ------------------------------------------------------------------------------------------ paths across sizes
PATH_COLS = (("c", "$\\tau{+}\\frac cm$"), ("p", "$p$"), ("pc", "$p{+}\\frac cm$"), ("lin", "Mean"))


def paths(res):
    """Rows: designs; entries: mean over the support sizes of the excess risk over per-size training (%).
    Last row: the largest value over designs and sizes."""
    rows = jsonl(os.path.join(res, "e5.jsonl"))
    if not rows:
        return None
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["design"]][r["tau"]] = r
    taus = sorted({r["tau"] for r in rows})
    lines = [r"\begin{tabular}{@{}l" + "rrrr" * len(taus) + "@{}}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{4}{c}{$\tau=%s$}" % t for t in taus) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 4 * i, 5 + 4 * i) for i in range(len(taus))),
             "Design & " + " & ".join(" & ".join(lab for _, lab in PATH_COLS) for _ in taus) + r" \\", r"\midrule"]
    worst = collections.defaultdict(list)
    means = collections.defaultdict(list)
    for d, lab in DESIGN.items():
        if d not in by:
            continue
        cells = []
        for t in taus:
            r = by[d].get(t)
            for k, _ in PATH_COLS:
                if r is None:
                    cells.append("")
                    continue
                exc = [100 * (r["risk"][m][k] / r["risk"][m]["size"] - 1) for m in sorted(r["risk"], key=int)]
                worst[(t, k)].append(max(exc))
                means[k].append(sum(exc) / len(exc))
                cells.append(f"{sum(exc) / len(exc):+.2f}")
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule", "Largest over designs and sizes & " + " & ".join(
        f"{max(worst[(t, k)]):+.2f}" if worst[(t, k)] else "" for t in taus for k, _ in PATH_COLS) + r" \\",
        r"\bottomrule", r"\end{tabular}"]
    write("x_paths.tex", lines)
    return dict(cells=len(rows), worst={k: max(v for (t, kk), vs in worst.items() if kk == k for v in vs) for k, _ in PATH_COLS},
                largest_mean={k: max(v) for k, v in means.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exploration", default=os.path.join(ROOT, "..", "v0.5", "exploracion_v06"))
    res = os.path.join(os.path.abspath(ap.parse_args().exploration), "resultados")
    os.makedirs(TAB, exist_ok=True)
    popapprox(res)
    hull(res)
    s2 = real(res, "e2", ("os", "lin", "fam3+lin", "fam4+lin", "t", "lgb"),
              ("OS", "Mean", "Family, local", "Family", "$t$ rule", "GBM"), "x_shapes.tex")
    s4 = real(res, ("e4", "e4b", "e4c"), ("fam", "fam_glob_pc", "fam_glob", "fam_glob_p", "t", "t_glob", "lin_glob"),
              ("per size", "$p{+}\\frac cm$", "$\\tau{+}\\frac cm$", "$p$", "per size", "one vector", "one $\\gamma$"),
              "x_onetheta.tex",
              top=" & & & Family & \\multicolumn{3}{c}{Family, one member, shape path} & \\multicolumn{2}{c}{$t$ rule} & Mean \\\\"
                  "\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}")
    s3 = real(res, "e3", ("gls:lin", "gls:fam", "gls:lgbrule", "lgbm:pooled", "lgbm:lin", "lgbm:fam", "lgbm:lgbrule"),
              ("Mean", "Family", "GBM rule", "None", "Mean", "Family", "GBM rule"), "x_backbone.tex",
              top=r" & & & \multicolumn{3}{c}{Linear backbone, head:} & \multicolumn{4}{c}{Tree backbone, head:} \\\cmidrule(lr){4-6}\cmidrule(lr){7-10}")
    s5 = paths(res)
    for name, s in (("shapes (e2)", s2), ("one theta (e4)", s4), ("backbone (e3)", s3)):
        if s:
            print(name, {k: f"{a}/{b}, mean distance {c:.2f}" for k, (a, b, c) in s.items()})
    if s5:
        print("paths (e5):", s5["cells"], "cells; largest excess over per-size training (%), any size:",
              {k: round(v, 2) for k, v in s5["worst"].items()}, "; largest mean over sizes:",
              {k: round(v, 2) for k, v in s5["largest_mean"].items()})


if __name__ == "__main__":
    main()
