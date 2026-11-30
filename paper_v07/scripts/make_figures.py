#!/usr/bin/env python3
"""Figures of the paper that depend on the experiments (the theory figures are written by scripts/paperfigs.py).

  python scripts/make_figures.py --results /path/to/results [--hook airbnb] [--out figures] [--png DIR]

Reads cells.json (results/tables_v06 if it exists, else results/tables) and results/oneshot/*.json, and writes, with
the file names that main.tex looks for:

  fig1_coverage.pdf        Figure 1: coverage by support size on one dataset (--hook), four panels, full width
  fig_bars.pdf             main results: mean reduction of the loss by support size, one column
  fig_oneshot.pdf          the best one-shot rule, one panel per dataset
  fig_loss_by_m.pdf        relative loss by support size at levels 0.95 and 0.05 (main text)
  fig_loss_by_m_full.pdf   the same at the three levels with more methods (appendix)
  fig_raw_coverage.pdf     coverage of the raw predictions, all datasets (appendix)
  fig_sim.pdf              simulation: excess loss relative to the better of TEB and BLUP (appendix)

All drawing is done by scripts/paperfigs.py, the same code and style as the provisional figures (black and grey,
one colour for the trained family). Method names follow scripts/make_tables.py: in the result files FAM is the
family of v0.5 and FAM1 the family of v0.6; here FAM means the family of v0.6 (and stays empty until that run exists).

A figure whose data are missing is skipped with a message, and its slot in the PDF stays visible.
Tested on synthetic files with the schema of experiments/aggregate.py (30 Nov 2026), not on real results.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import make_tables as MT  # noqa: E402  (loading, renaming of the methods, dataset labels)
import paperfigs as PF  # noqa: E402


def load_cells(results):
    path = os.path.join(MT.pick_folder(results, "tables"), "cells.json")
    js = MT.load_json(path)
    if js is None:
        return [], [], []
    MT.choose_keymap(js)
    js = MT.rename(js, MT.has_key(js, "FAM1"))
    return js.get("real", []) or [], js.get("blackbox", []) or [], js.get("sim", []) or []


def datasets_of(cells):
    names = {c["name"] for c in cells}
    return [d for d in MT.DS_ORDER if d in names] + sorted(n for n in names if n not in MT.DS_ORDER)


def nested(cells, key, methods, big_only=False, interval=False):
    """out[dataset label][tau][method][m] = value of `key` (or the (lo, hi) interval of the relative loss)."""
    out = {}
    for n in datasets_of(cells):
        for c in cells:
            if c["name"] != n or (big_only and not c.get("big")):
                continue
            cell = out.setdefault(MT.label(n).replace("\\_", "_"), {}).setdefault(float(c["tau"]), {})
            for m in methods:
                if interval:
                    lo, hi = (c.get("lo") or {}).get(m), (c.get("hi") or {}).get(m)
                    if MT.ok(lo) and MT.ok(hi):
                        cell.setdefault(m, {})[int(c["m"])] = (lo, hi)
                else:
                    v = (c.get(key) or {}).get(m)
                    if MT.ok(v):
                        cell.setdefault(m, {})[int(c["m"])] = v
    return out


def has_data(d, methods):
    return any(d.get(n, {}).get(t, {}).get(m) for n in d for t in d[n] for m in methods)


def fig_hook(plt, real, bb, hook, path, png, ms=MT.SIZES8):
    """Figure 1 of the 8-page version, four panels on one dataset: raw coverage of GPBoost, of the exact mode and of
    the exact mean at the marginal-likelihood scales, and coverage of the trained family with its size offsets, at
    levels 0.95 and 0.05."""
    cov = {}
    for cells, key, methods in ((real, "raw_cov", ("MODE_EB", "EB")), (bb, "raw_cov", ("GPB-FL",)), (real, "cov", ("FAM",)),
                                (bb, "cov_size", ("FAM",))):
        for c in cells:
            if c["name"] != hook:
                continue
            for m in methods:
                v = (c.get(key) or {}).get(m)
                if MT.ok(v):
                    cov.setdefault(float(c["tau"]), {}).setdefault(m, {}).setdefault(int(c["m"]), v)
    if not all(t in cov and "MODE_EB" in cov[t] and "FAM" in cov[t] for t in (0.05, 0.95)):
        return f"no coverage of the mode and of the family at levels 0.05 and 0.95 for {hook}"
    band = os.path.join(MT.ROOT, "figdata", f"band_{hook}.json")                 # written by scripts/band_data.py
    if not os.path.exists(band):
        return f"{band} is missing: run scripts/band_data.py"
    PF.fig_band(plt, json.load(open(band)), cov, path, png, ms=tuple(ms))
    return None


def fig_bars(plt, bb, path, png, ms=MT.SIZES8):
    """Main results figure of the 8-page version: mean reduction of the loss by support size (cells of the main
    table: black-box episodes, at least 200 groups)."""
    cells = [c for c in bb if c.get("big") and int(c["m"]) in ms and MT.ok(c["rel_size"].get("FAM"))]
    if not cells:
        return "no black-box cells with the trained family"
    gpb = MT.best_gpboost(cells)
    methods = [("BLUP", "mixed model"), (gpb, "GPBoost"), ("LightGBM", "LightGBM"), ("Emb-MLP", "embedding network"),
               ("FAM", "HSS")]
    if not any(MT.ok(c["rel_size"].get(gpb)) for c in cells):
        methods[1] = ("TEB", "tempered EB")
    vals = {}
    for k, _ in methods:
        vals[k] = {}
        for m in ms:
            v = MT.mean([c["rel_size"].get(k) for c in cells if int(c["m"]) == m])
            if MT.ok(v):
                vals[k][m] = -v
    methods = [(k, lab) for k, lab in methods if vals[k]]
    PF.fig_bars(plt, vals, path, png, ms=tuple(ms), methods=methods, ours="FAM")
    return None


def fig1(plt, real, bb, hook, path, png):
    lab = MT.label(hook).replace("\\_", "_")
    cov = nested(real, "raw_cov", ("OS", "MODE_EB", "EB", "FAM")).get(lab, {})
    covb = nested(bb, "raw_cov", ("GPB-FL", "Emb-add")).get(lab, {})
    for tau, d in covb.items():
        cov.setdefault(tau, {}).update(d)
    if not all(t in cov for t in (0.05, 0.95)):
        return f"no cells at levels 0.05 and 0.95 for {hook}"
    first = ("GPB-FL", "GPBoost (Fisher–Laplace)") if any("GPB-FL" in cov[t] for t in cov) else ("OS", "Order statistic")
    panels = (first, ("MODE_EB", "Posterior mode, EB scales"), ("EB", "Posterior mean, EB scales"), ("FAM", "HSS"))
    ms = sorted({m for t in (0.05, 0.95) for meth, _ in panels for m in cov[t].get(meth, {})})
    if not ms:
        return f"no raw coverage for {hook}"
    PF.fig_coverage(plt, cov, path, png, ms=tuple(ms), panels=panels)
    return None


def fig_oneshot(plt, folder, path, png):
    curves = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))) if folder and os.path.isdir(folder) else []:
        o = MT.load_json(f)
        if o and "deciles" in o:
            name = o.get("name", os.path.basename(f)[:-5])
            d = o["deciles"]
            curves[name] = dict(name=MT.label(name).replace("\\_", "_"), x=[r["mean_r1"] for r in d], q05=[r["q05"] for r in d],
                                q50=[r["q50"] for r in d], q95=[r["q95"] for r in d], slope=float(o.get("blup_slope", 0.0)))
            h = MT.load_json(os.path.join(MT.ROOT, "figdata", "oneshot_hss", name + ".json"))     # scripts/band_data.py --curves
            if h and "rules" in h:
                curves[name]["hss"] = dict(x=h["grid"], q05=h["rules"]["0.05"]["hss"], q50=h["rules"]["0.5"]["hss"],
                                           q95=h["rules"]["0.95"]["hss"])
    names = [d for d in MT.DS_ORDER if d in curves] + sorted(n for n in curves if n not in MT.DS_ORDER)
    if not names:
        return "no one-shot files"
    PF.fig_oneshot(plt, [curves[n] for n in names], path, png)
    return None


def fig_loss(plt, real, path, png, taus, methods):
    rel = nested(real, "rel", methods, big_only=True)
    rel = {n: {t: d for t, d in v.items() if t in taus} for n, v in rel.items()}
    rel = {n: v for n, v in rel.items() if v}
    if not has_data(rel, methods):
        return "no cells with at least 200 groups at these levels"
    err = nested(real, "rel", ("FAM",), big_only=True, interval=True)       # bootstrap interval of the family only
    PF.fig_loss(plt, rel, path, png, taus=taus, methods=methods, err=err)
    return None


def fig_raw_coverage(plt, real, bb, path, png, taus=(0.05, 0.95)):
    methods = ("OS", "MODE_EB", "EB", "TEB", "FAM")
    cov = nested(real, "raw_cov", methods)
    extra = nested(bb, "raw_cov", ("GPB-FL", "Emb-add"))
    for n, v in extra.items():
        for t, d in v.items():
            cov.setdefault(n, {}).setdefault(t, {}).update(d)
    if not has_data(cov, methods):
        return "no raw coverage"
    shown = methods + tuple(m for m in ("GPB-FL", "Emb-add") if has_data(cov, (m,)))
    ms = sorted({m for n in cov for t in cov[n] for meth in cov[n][t] for m in cov[n][t][meth]})
    PF.fig_raw_coverage(plt, cov, path, png, taus=taus, methods=shown, ms=tuple(ms))
    return None


def fig_sim(plt, sim, path, png, methods=("TEB", "BLUP", "2STEP", "FAM")):
    rows = [dict(design=s["design"], tau=float(s["tau"]), mean=s["mean"]) for s in sim
            if MT.ok((s.get("mean") or {}).get("TEB")) and MT.ok((s.get("mean") or {}).get("BLUP"))]
    if not rows:
        return "no simulation summary in cells.json"
    PF.fig_sim(plt, rows, path, png, methods=methods)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="the folder results/ of the experiments")
    ap.add_argument("--hook", default="airbnb", help="dataset of Figure 1")
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--oneshot", default=None, help="folder of oneshot_curve.py (default: <results>/oneshot)")
    ap.add_argument("--png", default=None, help="also write PNG previews to this folder")
    a = ap.parse_args()
    plt = PF.setup()
    os.makedirs(a.out, exist_ok=True)
    real, bb, sim = load_cells(a.results)
    jobs = [
        ("fig1_coverage.pdf", lambda p: fig_hook(plt, real, bb, a.hook, p, a.png)),
        ("fig_bars.pdf", lambda p: fig_bars(plt, bb, p, a.png)),
        ("fig_oneshot.pdf", lambda p: fig_oneshot(plt, a.oneshot or os.path.join(a.results, "oneshot"), p, a.png)),
        ("fig_loss_by_m.pdf", lambda p: fig_loss(plt, real, p, a.png, (0.95, 0.05), ("OS", "BLUP", "TEB", "2STEP", "FAM"))),
        ("fig_loss_by_m_full.pdf", lambda p: fig_loss(plt, real, p, a.png, (0.05, 0.5, 0.95),
                                                      ("OS", "MODE", "BLUP", "TEB", "2STEP", "TRULE", "FAM", "FAM_T"))),
        ("fig_raw_coverage.pdf", lambda p: fig_raw_coverage(plt, real, bb, p, a.png)),
        ("fig_sim.pdf", lambda p: fig_sim(plt, sim, p, a.png)),
    ]
    for name, job in jobs:
        msg = job(os.path.join(a.out, name))
        print(f"{name}: {'written' if msg is None else 'SKIPPED (' + msg + ')'}")


if __name__ == "__main__":
    main()
