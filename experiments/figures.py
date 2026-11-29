"""Figures from the aggregated results (needs matplotlib).

  python experiments/figures.py --tables results/tables --oneshot results/oneshot --out results/figures

  fig_raw_coverage.pdf   coverage of the raw predictions by support size, with the order-statistic law k/(m+1)
  fig_loss_by_m.pdf      pinball loss relative to pooled by support size, per dataset and level
  fig_oneshot.pdf        the optimal one-shot curve by decile of the observed residual (hockey stick)
  fig_sim.pdf            simulation: excess loss by design, relative to the better of TEB and BLUP

It reads cells.json written by experiments/aggregate.py and the JSON files of experiments/oneshot_curve.py.
Colours are from a colour-blind-safe palette and every series also has its own marker.

Status: not executed.
"""
import argparse
import glob
import json
import os

import numpy as np

PALETTE = {"OS": "#999999", "MODE_EB": "#E69F00", "MODE": "#E69F00", "EB": "#56B4E9", "TEB": "#0072B2",
           "BLUP": "#D55E00", "2STEP": "#CC79A7", "FAM": "#009E73", "AURORA": "#F0E442", "STACK": "#000000",
           "GPB-FL": "#E69F00", "GPB-TKC": "#56B4E9", "LightGBM": "#D55E00", "CatBoost": "#CC79A7",
           "Emb-add": "#999999", "Emb-MLP": "#000000"}
MARKERS = {"OS": "x", "MODE_EB": "v", "MODE": "v", "EB": "s", "TEB": "D", "BLUP": "^", "2STEP": "P", "FAM": "o",
           "AURORA": "*", "STACK": "h", "GPB-FL": "v", "GPB-TKC": "s", "LightGBM": "^", "CatBoost": "P",
           "Emb-add": "x", "Emb-MLP": "*"}
LABELS = {"OS": "order statistic", "MODE_EB": "posterior mode (EB)", "EB": "posterior mean (EB)", "TEB": "TEB v0.4",
          "BLUP": "mixed-model BLUP", "2STEP": "two-step", "FAM": "trained family"}


def style(m):
    return dict(color=PALETTE.get(m, "#444444"), marker=MARKERS.get(m, "o"), label=LABELS.get(m, m), lw=1.4, ms=5)


def grid(plt, n, ncol=3, w=3.4, h=2.8):
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig, axes.ravel()


def fig_raw_coverage(plt, cells, out, methods=("OS", "MODE_EB", "EB", "TEB")):
    keys = sorted({(c["name"], c["tau"]) for c in cells if c["tau"] != 0.5})
    if not keys:
        return
    fig, axes = grid(plt, len(keys))
    for ax, key in zip(axes, keys):
        sub = sorted([c for c in cells if (c["name"], c["tau"]) == key], key=lambda c: c["m"])
        ms = [c["m"] for c in sub]
        for m in methods:
            if all(m in c["raw_cov"] for c in sub):
                ax.plot(range(len(ms)), [c["raw_cov"][m] for c in sub], **style(m))
        law = [min(max(int(np.ceil(key[1] * m)), 1), m) / (m + 1) for m in ms]
        ax.plot(range(len(ms)), law, color="k", ls=":", lw=1.2, label="k / (m + 1)")
        ax.axhline(key[1], color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms)
        ax.set_title(f"{key[0]}, tau = {key[1]:g}", fontsize=9)
        ax.set_xlabel("support size m")
        ax.set_ylabel("coverage, no offset")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_raw_coverage.pdf"))


def fig_loss_by_m(plt, cells, out, methods=("OS", "TEB", "BLUP", "2STEP", "FAM")):
    keys = sorted({(c["name"], c["tau"]) for c in cells})
    if not keys:
        return
    fig, axes = grid(plt, len(keys))
    for ax, key in zip(axes, keys):
        sub = sorted([c for c in cells if (c["name"], c["tau"]) == key], key=lambda c: c["m"])
        ms = [c["m"] for c in sub]
        for m in methods:
            if all(m in c["rel"] for c in sub):
                ax.plot(range(len(ms)), [c["rel"][m] for c in sub], **style(m))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms)
        ax.set_title(f"{key[0]}, tau = {key[1]:g}", fontsize=9)
        ax.set_xlabel("support size m")
        ax.set_ylabel("loss vs pooled (%)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_loss_by_m.pdf"))


def fig_oneshot(plt, folder, out):
    files = sorted(glob.glob(os.path.join(folder, "*.json"))) if folder and os.path.isdir(folder) else []
    if not files:
        return
    fig, axes = grid(plt, len(files))
    for ax, f in zip(axes, files):
        o = json.load(open(f))
        x = [d["mean_r1"] for d in o["deciles"]]
        for key, col, mk in (("q05", "#0072B2", "v"), ("q50", "#000000", "o"), ("q95", "#D55E00", "^")):
            ax.plot(x, [d[key] for d in o["deciles"]], color=col, marker=mk, ms=4, lw=1.4,
                    label={"q05": "0.05", "q50": "0.5", "q95": "0.95"}[key])
        lim = [min(x), max(x)]
        ax.plot(lim, [o["blup_slope"] * v for v in lim], color="#999999", ls="--", lw=1, label="mixed-model slope")
        ax.set_title(o["name"], fontsize=9)
        ax.set_xlabel("observed residual r1 (mean of its decile)")
        ax.set_ylabel("quantiles of a second residual r2")
    axes[0].legend(fontsize=7, frameon=False, title="level")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_oneshot.pdf"))


def fig_sim(plt, sim, out, methods=("TEB", "BLUP", "2STEP", "FAM")):
    if not sim:
        return
    labels = [f"{s['design']}\n{s['tau']:g}" for s in sim]
    fig, ax = plt.subplots(figsize=(max(6.0, 0.55 * len(sim)), 3.2))
    x = np.arange(len(sim))
    for j, m in enumerate(methods):
        vals = []
        for s in sim:
            ref = min(s["mean"].get("TEB", np.inf), s["mean"].get("BLUP", np.inf))
            vals.append(100 * (s["mean"][m] / ref - 1) if m in s["mean"] and np.isfinite(ref) else np.nan)
        st = style(m)
        ax.plot(x + 0.12 * (j - 1.5), vals, ls="none", marker=st["marker"], color=st["color"], ms=6, label=st["label"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("excess loss vs the better of TEB and BLUP (%)")
    ax.legend(fontsize=7, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_sim.pdf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--oneshot", default="results/oneshot")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.tables, "cells.json")
    data = json.load(open(path)) if os.path.exists(path) else dict(real=[], sim=[])
    cells = [c for c in data.get("real", []) if c.get("big")]
    fig_raw_coverage(plt, cells, a.out)
    fig_loss_by_m(plt, cells, a.out)
    fig_oneshot(plt, a.oneshot, a.out)
    fig_sim(plt, data.get("sim", []), a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
