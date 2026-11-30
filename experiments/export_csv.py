"""Every table the manuscript needs (paper/main.tex, Section 5 and Appendix "Experiments to regenerate"), in one
long-format CSV, so that the numbers can be moved into the LaTeX source without reading results/.

  python experiments/export_csv.py [--tables results/tables_v06] [--sim results/sim/sim.jsonl] [--out docs/tablas_paper.csv]

Columns: table, dataset, design, tau, m, method, metric, value, lo, hi, n, note
  table     which table of the paper the row belongs to (see TABLES below)
  m         support size (real data) or training size of the group (simulation); "all" when averaged
  lo, hi    95% bootstrap interval over groups when the source has one
  n         number of groups (real data) or replicates (simulation) behind the value

Run it after experiments/aggregate_v06.py (it reads cells.json of that folder) or after aggregate.py with
--tables results/tables.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

TABLES = {
    "datasets": "tab:datasets. Real datasets: rows, groups, median group size, share of singletons, covariates",
    "real_loss": "Real data, closed-form methods: pinball loss relative to the pooled predictor (%), size offsets, "
                 "mean over fold assignments, 95% bootstrap interval over groups",
    "real_loss_dataset": "Real data, closed-form methods: mean relative loss per dataset (%), cells with >= 200 groups",
    "bb_loss": "Black-box competitors and our methods on the same episodes: relative loss (%) with size offsets "
               "(metric loss_size) and with one global offset (metric loss_global)",
    "bb_vs_ref": "Black-box table: loss of the method minus loss of the reference method (points), 95% bootstrap "
                 "interval; positive = the reference is better",
    "bb_loss_dataset": "Black-box table: mean relative loss per dataset (%), size offsets, cells with >= 200 groups",
    "coverage_size": "RQ2. Coverage after the size offset, by dataset, level and support size",
    "coverage_error": "RQ2. Coverage error by size, sum_m w_m |cov_m - tau| (w_m = share of episodes), and worst size",
    "raw_coverage": "RQ1 (fig:coverage, cor:kn1). Coverage of the raw predictions (no offset) and the law k/(m+1)",
    "ablation": "RQ4. Our method and its variants and components, relative loss (%), cells with >= 200 groups",
    "sim_excess": "Simulation: excess pinball loss x100 by design, level and method (mean and s.e. over replicates)",
    "sim_coverage": "Simulation: coverage by group size (mean over replicates)",
    "timing": "Computing times: mean seconds per run (dataset, level, seed) and per model fit",
    "checkpoint": "Checkpoint of 20 December: the criteria and the verdict",
}

ORDER_FIELDS = ["table", "dataset", "design", "tau", "m", "method", "metric", "value", "lo", "hi", "n", "note"]


def num(x):
    return None if x is None else float(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="results/tables_v06")
    ap.add_argument("--real", default="results/real_v06")
    ap.add_argument("--blackbox", default="results/blackbox_v06")
    ap.add_argument("--sim", default="results/sim/sim.jsonl")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ref", default="FAMK")
    ap.add_argument("--out", default="docs/tablas_paper.csv")
    a = ap.parse_args()
    rows = []

    def add(table, **kw):
        r = dict(table=table)
        r.update(kw)
        rows.append(r)

    # ---------------------------------------------------------------- datasets
    for f in sorted(glob.glob(os.path.join(a.data, "*.json"))):
        d = json.load(open(f))
        nm = d.get("name", os.path.splitext(os.path.basename(f))[0])
        for k in ("rows", "groups", "median_size", "share_singletons", "share_groups_le3", "max_size", "p",
                  "groups_ge2", "groups_ge6", "groups_ge11", "response_sd"):
            if k in d:
                add("datasets", dataset=nm, metric=k, value=d[k])

    C = json.load(open(os.path.join(a.tables, "cells.json")))

    # ---------------------------------------------------------------- real data, closed form
    per_ds = defaultdict(lambda: defaultdict(list))
    cov_err = defaultdict(lambda: defaultdict(list))
    for c in C["real"]:
        for meth, v in c["rel"].items():
            if meth == "pooled":
                continue
            add("real_loss", dataset=c["name"], tau=c["tau"], m=c["m"], method=meth, metric="rel_loss_pct",
                value=v, lo=c["lo"].get(meth), hi=c["hi"].get(meth), n=c["groups"],
                note="" if c["big"] else "fewer than 200 groups")
            if c["big"]:
                per_ds[(c["name"], meth)]["rel"].append(v)
        for meth, v in c["cov"].items():
            add("coverage_size", dataset=c["name"], tau=c["tau"], m=c["m"], method=meth, metric="coverage",
                value=v, n=c["groups"])
            cov_err[(c["name"], c["tau"], meth)]["dev"].append(abs(v - c["tau"]))
            cov_err[(c["name"], c["tau"], meth)]["w"].append(c["groups"])
        km = int(np.ceil(c["tau"] * c["m"]))
        add("raw_coverage", dataset=c["name"], tau=c["tau"], m=c["m"], method="k/(m+1)", metric="coverage",
            value=km / (c["m"] + 1), n=c["groups"], note=f"k = ceil(tau m) = {km}")
        for meth, v in c["raw_cov"].items():
            add("raw_coverage", dataset=c["name"], tau=c["tau"], m=c["m"], method=meth, metric="coverage",
                value=v, n=c["groups"])
    for (ds, meth), d in sorted(per_ds.items()):
        add("real_loss_dataset", dataset=ds, method=meth, metric="mean_rel_loss_pct", value=float(np.mean(d["rel"])),
            n=len(d["rel"]), note="n = cells")
    for (ds, tau, meth), d in sorted(cov_err.items()):
        w = np.array(d["w"], float)
        dev = np.array(d["dev"])
        add("coverage_error", dataset=ds, tau=tau, m="all", method=meth, metric="weighted_abs_error",
            value=float(np.sum(w * dev) / w.sum()), note="weights = groups per support size")
        add("coverage_error", dataset=ds, tau=tau, m="all", method=meth, metric="worst_size_abs_error",
            value=float(dev.max()))

    # ---------------------------------------------------------------- black-box table
    bb_ds = defaultdict(list)
    for c in C["blackbox"]:
        note = "" if c["big"] else "fewer than 200 groups"
        for meth in c["rel_size"]:
            if meth == "pooled":
                continue
            add("bb_loss", dataset=c["name"], tau=c["tau"], m=c["m"], method=meth, metric="loss_size",
                value=c["rel_size"][meth], n=c["groups"], note=note)
            add("bb_loss", dataset=c["name"], tau=c["tau"], m=c["m"], method=meth, metric="loss_global",
                value=c["rel_global"].get(meth), n=c["groups"], note=note)
            add("raw_coverage", dataset=c["name"], tau=c["tau"], m=c["m"], method=meth, metric="coverage_bbtable",
                value=c["raw_cov"].get(meth), n=c["groups"], note="black-box table episodes")
            add("coverage_size", dataset=c["name"], tau=c["tau"], m=c["m"], method=meth, metric="coverage_bbtable",
                value=c["cov_size"].get(meth), n=c["groups"], note="black-box table episodes")
            vs = c["vs_fam"].get(meth)
            if vs and meth != a.ref:
                add("bb_vs_ref", dataset=c["name"], tau=c["tau"], m=c["m"], method=meth,
                    metric=f"loss_minus_{a.ref}_pts", value=vs[0], lo=vs[1], hi=vs[2], n=c["groups"], note=note)
            if c["big"]:
                bb_ds[(c["name"], meth)].append(c["rel_size"][meth])
    for (ds, meth), v in sorted(bb_ds.items()):
        add("bb_loss_dataset", dataset=ds, method=meth, metric="mean_rel_loss_pct", value=float(np.mean(v)),
            n=len(v), note="n = cells")

    # ---------------------------------------------------------------- ablations (cells with >= 200 groups)
    abl = ["OS", "MODE_EB", "MODE", "EB", "TEB", "FAM_A", "FAM_B", "FAM", "FAM1_A", "FAM1_B", "FAM1_P", "FAM1_C",
           "FAM1", "MEAN_T", "FAM1_T", "MEAN_TQ", "FAM1_TQ", "MEAN_N", "FAM1_N", "FAM1_BB", "FAMK_F", "FAMK_Z", "FAMK"]
    big = [c for c in C["real"] if c["big"]]
    for meth in abl:
        v = [c["rel"][meth] for c in big if c["rel"].get(meth) is not None]
        if v:
            add("ablation", dataset="all", m="all", method=meth, metric="mean_rel_loss_pct", value=float(np.mean(v)),
                n=len(v), note="n = cells; closed-form table, size offsets")
    for c in C["blackbox"]:          # global vs size offsets for our method and the black boxes
        if c["big"] and a.ref in c["rel_size"]:
            add("ablation", dataset=c["name"], tau=c["tau"], m=c["m"], method=a.ref, metric="size_minus_global_pts",
                value=c["rel_size"][a.ref] - c["rel_global"][a.ref], n=c["groups"],
                note="negative = size offsets help")

    # ---------------------------------------------------------------- simulation
    if os.path.exists(a.sim):
        R = [json.loads(l) for l in open(a.sim)]
        ex, cv = defaultdict(list), defaultdict(list)
        for r in R:
            for meth, d in r["methods"].items():
                ex[(r["design"], r["tau"], meth)].append(d["excess"])
                for n, v in d.get("cov_by", {}).items():
                    cv[(r["design"], r["tau"], meth, int(n))].append(v)
        for (des, tau, meth), v in sorted(ex.items()):
            v = np.array(v, float)
            add("sim_excess", design=des, tau=tau, m="all", method=meth, metric="excess_x100", value=float(v.mean()),
                lo=float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None, n=v.size,
                note="lo = standard error over replicates")
        for (des, tau, meth, n), v in sorted(cv.items()):
            add("sim_coverage", design=des, tau=tau, m=n, method=meth, metric="coverage", value=float(np.mean(v)),
                n=len(v))

    # ---------------------------------------------------------------- timings
    for folder, kind in ((a.real, "closed_form"), (a.blackbox, "blackbox")):
        secs, fits = defaultdict(list), defaultdict(list)
        for f in glob.glob(os.path.join(folder, "*.json")):
            d = json.load(open(f))
            secs[d["name"]].append(d.get("seconds", np.nan))
            for meth, s in (d.get("fit_seconds") or {}).items():
                fits[(d["name"], meth)].append(s)
        for ds, v in sorted(secs.items()):
            add("timing", dataset=ds, method=kind, metric="seconds_per_run", value=float(np.nanmean(v)), n=len(v),
                note="one run = one (level, seed); several processes in parallel on an i5-12450H")
        for (ds, meth), v in sorted(fits.items()):
            add("timing", dataset=ds, method=meth, metric="seconds_per_fit", value=float(np.mean(v)), n=len(v))

    # ---------------------------------------------------------------- checkpoint
    for k, v in C["checkpoint"].items():
        add("checkpoint", metric=k, value=json.dumps(v) if isinstance(v, (list, dict)) else v)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ORDER_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (round(r[k], 6) if isinstance(r.get(k), float) else r[k]))
                        for k in ORDER_FIELDS})
    with open(os.path.splitext(a.out)[0] + "_LEEME.md", "w") as fh:
        fh.write("# Tablas para el manuscrito\n\n")
        fh.write(f"`{os.path.basename(a.out)}` reúne en formato largo todas las tablas que pide `paper/main.tex` "
                 "(sección 5 y apéndice \"Experiments to regenerate\"). Se genera con `experiments/export_csv.py`.\n\n")
        fh.write(f"Método de referencia: `{a.ref}`. Columnas: " + ", ".join(f"`{c}`" for c in ORDER_FIELDS) + ".\n\n")
        fh.write("| `table` | Qué es | Filas |\n|---|---|---|\n")
        cnt = defaultdict(int)
        for r in rows:
            cnt[r["table"]] += 1
        for t, desc in TABLES.items():
            fh.write(f"| `{t}` | {desc} | {cnt.get(t, 0)} |\n")
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
