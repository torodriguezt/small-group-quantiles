#!/usr/bin/env python3
"""Candidate layouts for the main results figure (to choose one; not final figures).

Data: the exploratory run of 30 Nov 2026 with ONE fold assignment (repo/results/diag/bb and bbk): the family on the
selected backbone (FAM1_BB) against the embedding network, LightGBM with the category, TEB, BLUP and the two-step
rule, same episodes, one conformal offset per support size. Cells with at least 200 groups, support sizes 1 to 5.

  python scripts/fig_options.py        ->  figures/opciones/opcion_{A,B,C,D}.png and .pdf
"""
import glob
import json
import os

import numpy as np

import paperfigs as PF

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DIAG = os.path.join(ROOT, "..", "repo", "results", "diag")
OUT = os.path.join(ROOT, "figures", "opciones")
OURS = "FAM1_BB"
RIVALS = ("Emb-MLP", "LightGBM", "TEB", "BLUP", "2STEP")
RLAB = {"Emb-MLP": "embedding network", "LightGBM": "LightGBM", "TEB": "TEB", "BLUP": "mixed model", "2STEP": "two-step"}
DS = (("airbnb", "Airbnb"), ("auimport", "AU import"), ("rossmann", "Rossmann"), ("vehicles", "Vehicles"), ("wages", "Wages"))
MS = (1, 2, 3, 5)
TAUS = (0.05, 0.5, 0.95)
INK, DARK, MID, LIGHT, ACC = PF.INK, PF.DARK, PF.MID, PF.LIGHT, PF.ACCENT


def load():
    cell = {}
    for d in ("bb", "bbk"):
        for f in sorted(glob.glob(os.path.join(DIAG, d, "*_seed0.json"))):
            js = json.load(open(f))
            for m, c in js["by_m"].items():
                if c["groups"] < 200:
                    continue
                base = c["loss_size"]["pooled"]
                rec = cell.setdefault((js["name"], float(js["tau"]), int(m)), {})
                for k, v in c["loss_size"].items():
                    rec.setdefault(k, 100 * (v / base - 1))
    return cell


def best_rival(c):
    return min(c[k] for k in RIVALS if k in c)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)


def option_a(plt, cell):
    """Gap to the best rival by support size: everything below zero is a win."""
    fig, axes = plt.subplots(1, 3, figsize=(PF.WIDTH, 2.0), sharey=True)
    marks = ("o", "s", "^", "D", "v")
    for ax, tau in zip(axes, TAUS):
        ax.axhline(0, color=INK, lw=0.6)
        ax.axhspan(0, 20, color=LIGHT, alpha=0.35, lw=0)
        allv = {m: [] for m in MS}
        for (key, lab), mk in zip(DS, marks):
            xs, ys = [], []
            for i, m in enumerate(MS):
                c = cell.get((key, tau, m))
                if c and OURS in c:
                    xs.append(i)
                    ys.append(c[OURS] - best_rival(c))
                    allv[m].append(ys[-1])
            ax.plot(xs, ys, color=MID, lw=0.6, marker=mk, ms=3.6, mfc="white", mec=DARK, mew=0.7, label=lab)
        ax.plot(range(len(MS)), [np.mean(allv[m]) for m in MS], color=ACC, lw=1.8, marker="o", ms=5, label="mean of the datasets")
        ax.set_xticks(range(len(MS)))
        ax.set_xticklabels([str(m) for m in MS])
        ax.set_title(f"$\\tau={tau:g}$")
        ax.set_xlabel("observations of the category, $m$")
        ax.set_ylim(-16, 8)
    axes[0].set_ylabel("loss of the family minus loss\nof the best competitor (points)")
    axes[0].annotate("family better", (0.03, 0.06), xycoords="axes fraction", fontsize=6.5, color=ACC)
    axes[0].annotate("competitor better", (0.03, 0.90), xycoords="axes fraction", fontsize=6.5, color=DARK)
    rows = PF.top_legend(fig, axes, ncol=6)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, PF.top_margin(fig, rows)))
    save(fig, "opcion_A")
    plt.close(fig)


def option_b(plt, cell):
    """A shaded table: one block per level, datasets by support size, the gap to the best rival in each cell."""
    fig, axes = plt.subplots(1, 3, figsize=(PF.WIDTH, 1.75))
    for ax, tau in zip(axes, TAUS):
        for i, (key, lab) in enumerate(DS):
            for j, m in enumerate(MS):
                c = cell.get((key, tau, m))
                if not c or OURS not in c:
                    ax.text(j, i, "·", ha="center", va="center", color=MID, fontsize=7)
                    continue
                g = c[OURS] - best_rival(c)
                if g < 0:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=ACC, alpha=min(0.12 + 0.07 * abs(g), 0.85), lw=0))
                else:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=MID, alpha=min(0.12 + 0.07 * abs(g), 0.6), lw=0))
                ax.text(j, i, f"{g:+.1f}", ha="center", va="center", fontsize=6.8, color="white" if g < -7 else INK)
        ax.set_xlim(-0.5, len(MS) - 0.5)
        ax.set_ylim(len(DS) - 0.5, -0.5)
        ax.set_xticks(range(len(MS)))
        ax.set_xticklabels([str(m) for m in MS])
        ax.set_yticks(range(len(DS)))
        ax.set_yticklabels([lab for _, lab in DS] if tau == TAUS[0] else [])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"$\\tau={tau:g}$")
        ax.set_xlabel("observations of the category, $m$")
    fig.text(0.5, 0.005, "loss of the family minus loss of the best competitor, in points (blue: the family is better)", ha="center", fontsize=6.8)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.06, 1, 1))
    save(fig, "opcion_B")
    plt.close(fig)


def option_c(plt, cell):
    """Bars: mean relative loss of each method by support size (average over datasets and levels)."""
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    meths = ("BLUP", "TEB", "LightGBM", "Emb-MLP", OURS)
    cols = (LIGHT, MID, MID, DARK, ACC)
    hatch = (None, None, "////", None, None)
    w = 0.16
    for k, (me, co, ha) in enumerate(zip(meths, cols, hatch)):
        vals = []
        for m in MS:
            v = [c[me] for (d, t, mm), c in cell.items() if mm == m and me in c and OURS in c]
            vals.append(-np.mean(v))
        ax.bar(np.arange(len(MS)) + (k - 2) * w, vals, w * 0.92, color=co, hatch=ha, edgecolor="white" if ha else co, lw=0.3,
               label="trained family" if me == OURS else RLAB[me])
    ax.set_xticks(range(len(MS)))
    ax.set_xticklabels([str(m) for m in MS])
    ax.set_xlabel("observations of the category, $m$")
    ax.set_ylabel("reduction of the pinball loss\nover the pooled predictor (%)")
    ax.legend(ncol=2, loc="upper left", fontsize=6, handlelength=1.4, columnspacing=1.0)
    ax.set_ylim(0, 48)
    fig.tight_layout(pad=0.3)
    save(fig, "opcion_C")
    plt.close(fig)


def option_d(plt, cell):
    """Dumbbells: for each dataset, the best competitor (open) and the family (filled), one panel per support size."""
    sizes = (1, 2, 3)
    fig, axes = plt.subplots(1, len(sizes), figsize=(PF.WIDTH, 1.75), sharey=True)
    for ax, m in zip(axes, sizes):
        for i, (key, lab) in enumerate(DS):
            cs = [cell[(key, t, m)] for t in TAUS if (key, t, m) in cell and OURS in cell[(key, t, m)]]
            if not cs:
                continue
            ours = -np.mean([c[OURS] for c in cs])
            net = -np.mean([c["Emb-MLP"] for c in cs])
            mix = -np.mean([min(c["BLUP"], c["TEB"], c["2STEP"]) for c in cs])
            ax.plot([min(net, mix, ours), max(net, mix, ours)], [i, i], color=LIGHT, lw=1.4, zorder=1, solid_capstyle="round")
            ax.plot(mix, i, ls="none", marker="s", ms=4.6, mfc="white", mec=DARK, mew=0.9, zorder=2, label="best mixed-model rule")
            ax.plot(net, i, ls="none", marker="D", ms=4.4, mfc="white", mec=INK, mew=0.9, zorder=2, label="embedding network")
            ax.plot(ours, i, ls="none", marker="o", ms=5.6, color=ACC, zorder=3, label="trained family")
        ax.set_ylim(len(DS) - 0.5, -0.5)
        ax.set_yticks(range(len(DS)))
        ax.set_yticklabels([lab for _, lab in DS])
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{m} observation{'s' if m > 1 else ''} of the category")
        ax.set_xlabel("reduction of the loss over pooled (%)")
        ax.set_xlim(0, 65)
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.legend(uniq.values(), uniq.keys(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, PF.top_margin(fig, 1)))
    save(fig, "opcion_D")
    plt.close(fig)


if __name__ == "__main__":
    plt = PF.setup()
    cell = load()
    for f in (option_a, option_b, option_c, option_d):
        f(plt, cell)
    wins = [(k, c[OURS] - best_rival(c)) for k, c in cell.items() if OURS in c and k[2] in MS]
    print(len(wins), "cells with m <= 5;", sum(g < 0 for _, g in wins), "with the family ahead of the best competitor;",
          sum(g <= 1 for _, g in wins), "within one point or better")
    for m in MS:
        g = [x for (k, x) in wins if k[2] == m]
        print(f"  m={m}: mean gap {np.mean(g):+.1f}, ahead in {sum(x < 0 for x in g)}/{len(g)}")
    print("written to", OUT)
