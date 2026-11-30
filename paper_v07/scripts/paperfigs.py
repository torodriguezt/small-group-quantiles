#!/usr/bin/env python3
"""Drawing code of the figures of the paper, with one style for all of them.

Each function takes plain data and writes one PDF. Run as a script it writes the PROVISIONAL figures
(figures/provisional/*_prov.pdf) from what exists on 29 Nov 2026:

  fig1_coverage_prov.pdf       simulation (scripts/prov_sim_coverage.py); no real raw coverage exists yet
  fig_oneshot_prov.pdf         prototypes: Airbnb proxy, vehicles, Rossmann (exploracion_v05/resultados)
  fig_loss_by_m_prov.pdf       prototypes, one fold assignment
  fig_loss_by_m_full_prov.pdf  prototypes
  fig_raw_coverage_prov.pdf    simulation
  fig_sim_prov.pdf             prototype simulation, two replicates
and the theory figures figures/fig_family.pdf and figures/fig_geometry.pdf, which are final (no experiment is
involved; fig_geometry is for the appendix).

  python scripts/paperfigs.py [--png DIR]      # --png also writes previews

Style: black and grey, one colour. The colour (a dark blue) means "the trained family" and nothing else, in
every figure. Every other method is black or grey and is told apart by its marker and its dash pattern, so the
figures read the same in greyscale. Black is for the two ends of the family (order statistic and mode; shrunken
mean), grey for the other baselines. No grid, thin axes, open markers for baselines and a filled one for the family.
"""
import argparse
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROTO = os.path.join(os.path.dirname(ROOT), "v0.4", "exploracion_v05", "resultados")

INK, DARK, MID, LIGHT = "#000000", "#4d4d4d", "#8c8c8c", "#c8c8c8"
ACCENT = "#1757ac"                             # the only colour: the trained family
DASH, DOT, DASHDOT = (0, (4.5, 2.2)), (0, (1, 1.7)), (0, (5, 1.8, 1, 1.8))
# method -> colour, marker, filled, line style, line width, marker size, label, z-order
STYLE = {
    "FAM": (ACCENT, "o", True, "-", 1.5, 4.3, "HSS", 6),
    "OS": (INK, "v", False, "-", 0.9, 4.2, "order statistic", 4),
    "MODE": (INK, "x", False, DOT, 0.9, 3.8, "mode, tuned decay", 3),
    "MODE_EB": (INK, "x", False, DOT, 0.9, 3.8, "mode, EB scales", 3),
    "BLUP": (INK, "^", False, DASH, 0.9, 4.2, "shrunken mean (BLUP)", 4),
    "TEB": (MID, "D", False, "-", 0.8, 3.4, "TEB", 2),
    "2STEP": (MID, "s", False, DASH, 0.8, 3.5, "2-step", 2),
    "EB": (MID, "p", False, DASH, 0.8, 4.0, "mean, EB scales", 2),
    # the family on the tree backbone is still "the trained family": same colour, open marker, dashed
    "FAM_T": (ACCENT, "o", False, DASH, 1.2, 4.3, "HSS, tree backbone", 5),
    "TREE": (INK, "s", False, DASHDOT, 0.9, 3.6, "tree backbone alone", 3),
    "TRULE": (DARK, "P", False, DASHDOT, 0.8, 4.0, "location\u2013scale ($t$) rule", 3),
    "AURORA_KNN": (MID, "d", False, DOT, 0.8, 3.8, "Aurora-kNN", 2),
    "GBM_OS": (MID, "<", False, DOT, 0.8, 3.8, "GBM on order statistics", 2),
    "GPB-FL": (DARK, "h", False, DASHDOT, 0.8, 4.2, "GPBoost", 3),
    "Emb-add": (DARK, "*", False, DOT, 0.8, 5.0, "pinball embedding", 3),
}
WIDTH = 6.75                                   # text width of the ICML page, inches
DESIGN_ORDER = ("normal", "t3", "skewed_het", "group_scale", "het_strong", "locscale", "informative", "informative_strong")
DESIGN_LABEL = {"normal": "normal", "t3": "$t_3$ errors", "skewed_het": "skewed, heteroscedastic",
                "group_scale": "group-specific scale", "het_strong": "strong heteroscedasticity", "locscale": "location–scale",
                "informative": "informative size", "informative_strong": "informative size, strong"}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 7.5, "axes.titlesize": 7.8,
        "axes.titlelocation": "center", "axes.titlepad": 4, "axes.edgecolor": INK, "axes.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4, "xtick.minor.size": 1.4, "xtick.minor.width": 0.4,
        "legend.frameon": False, "legend.fontsize": 6.5, "legend.handlelength": 2.6, "legend.columnspacing": 1.5,
        "legend.handletextpad": 0.5, "lines.dash_capstyle": "butt", "savefig.pad_inches": 0.02,
    })
    return plt


def draw(ax, x, y, method, label=True, err=None):
    """One series. err: optional list of (low, high) drawn as thin bars (bootstrap intervals in the final runs)."""
    col, mk, filled, ls, lw, ms, lab, z = STYLE[method]
    pts = [(a, b, e) for a, b, e in zip(x, y, err or [None] * len(x)) if b is not None and np.isfinite(b)]
    if not pts:
        return
    for a, _, e in pts:
        if e is not None:
            ax.plot([a, a], list(e), color=col, lw=0.6, zorder=z, solid_capstyle="butt")
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=lw, marker=mk, ms=ms, zorder=z,
            mfc=col if filled else "white", mec=col, mew=0.8, label=lab if label else None, clip_on=False)


def top_legend(fig, axes, ncol=None, extra=()):
    handles, labels = [], []
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    handles += [h for h, _ in extra]
    labels += [l for _, l in extra]
    ncol = ncol or len(labels)
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))
    return int(np.ceil(len(labels) / ncol))


def top_margin(fig, rows=1):
    """Fraction of the figure height left free for a legend of `rows` rows above the panels."""
    return 1 - (0.05 + 0.125 * rows) / fig.get_figheight()


def strip(ax, text):
    """Row label on the right edge of a row of panels."""
    ax.annotate(text, (1.0, 0.5), (5, 0), xycoords="axes fraction", textcoords="offset points", rotation=270,
                ha="left", va="center", fontsize=7.5)


def save(fig, path, png=None):
    fig.savefig(path)
    if png:
        os.makedirs(png, exist_ok=True)
        fig.savefig(os.path.join(png, os.path.basename(path)[:-4] + ".png"), dpi=220)


def law(tau, m):
    return min(max(int(np.ceil(tau * m - 1e-12)), 1), m) / (m + 1.0)


# ------------------------------------------------------------------------------------------ Figure 1
def fig_coverage(plt, cov, path, png=None, ms=(1, 2, 3, 4, 5, 6),
                 panels=(("OS", "Order statistic"), ("MODE_EB", "Posterior mode, EB scales"),
                         ("EB", "Posterior mean, EB scales"), ("FAM", "HSS"))):
    """cov[tau][method][m] = share of queries below the raw prediction. Two levels, one panel per method.
    The thin segment from the nominal level to each point is the miscoverage."""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 1.95), sharey=True)
    x = np.arange(len(ms))
    for ax, (method, title) in zip(axes, panels):
        col = ACCENT if method == "FAM" else INK
        for tau, mk, filled in ((0.05, "s", False), (0.95, "o", True)):
            ax.axhline(tau, color=INK, lw=0.5, ls=DASH, zorder=1)
            ax.plot(x, [law(tau, m) for m in ms], color=MID, lw=0.8, ls=DOT, zorder=1)
            y = np.array([cov[tau].get(method, {}).get(m, np.nan) for m in ms], float)
            ax.vlines(x[np.isfinite(y)], tau, y[np.isfinite(y)], color=LIGHT, lw=0.9, zorder=2)
            ax.plot(x, y, ls="none", marker=mk, ms=4.4, color=col, mfc=col if filled else "white", mec=col, mew=0.9,
                    zorder=3, clip_on=False)
        ax.set_xticks(x)
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_ylim(0, 1)
        ax.set_yticks([0.05, 0.25, 0.5, 0.75, 0.95])
        ax.set_xlim(-0.5, len(ms) - 0.5)
        ax.set_title(title, fontweight="bold" if method == "FAM" else "normal")
    for i, frac in enumerate(("1/2", "2/3", "3/4")):
        if i < len(ms) and ms[i] == i + 1:
            axes[0].annotate(frac, (i, law(0.95, ms[i])), (7, 0) if i == 0 else (4.5, -6.5),
                             textcoords="offset points", fontsize=6, color=DARK, ha="left", va="center")
    axes[0].set_ylabel("share of queries below\nthe fitted quantile")
    h = fig.get_figheight()
    fig.text(0.5, 0.20 / h, "observations of the group available to the prediction, $m$", ha="center", va="bottom",
             fontsize=7.5)
    key = [(Line2D([], [], ls="none", marker="o", ms=4.4, color=INK), "fitted 0.95 quantile"),
           (Line2D([], [], ls="none", marker="s", ms=4.4, color=INK, mfc="white", mew=0.9), "fitted 0.05 quantile"),
           (Line2D([], [], color=INK, lw=0.5, ls=DASH), "nominal level"),
           (Line2D([], [], color=MID, lw=0.8, ls=DOT), "order-statistic law $k/(m+1)$")]
    fig.legend([k for k, _ in key], [l for _, l in key], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0.35 / h, 1, 1))
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ Figure 1, the story
def _pct(v):
    return f"{100 * v:.0f}%"


STORY = (("GPB-FL", "GPBoost\n(Laplace approximation)"), ("MODE_EB", "Exact\nposterior mode"),
         ("EB", "Exact\nposterior mean"), ("FAM", "Hockey-stick\nshrinkage (HSS)"))


def fig_story(plt, cov, path, png=None, ms=(1, 2, 3, 5), taus=(0.95, 0.05), panels=STORY, ours="FAM"):
    """cov[tau][method][m] = share of new responses below the fitted tau-quantile. One panel per method: the three
    that set the scales by marginal likelihood, in black, then a rule and the trained family, in the one colour.
    Circles: fitted 0.95 quantile; squares: fitted 0.05 quantile; dashed: nominal levels; dotted: the coverage of an
    order statistic, k/(m+1)."""
    from matplotlib.lines import Line2D
    n = len(panels)
    fig = plt.figure(figsize=(WIDTH, 1.95))
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] * (n - 1) + [0.16, 1], left=0.075, right=0.995, top=0.83, bottom=0.29,
                          wspace=0.10)
    axes = [fig.add_subplot(gs[0, j if j < n - 1 else n]) for j in range(n)]
    grid = np.linspace(ms[0], ms[-1], 60)
    hi, lo = max(taus), min(taus)
    for ax, (key, title) in zip(axes, panels):
        mine = key == ours
        col = ACCENT if mine else INK
        ax.plot(grid, grid / (grid + 1), color=MID, lw=0.9, ls=DOT, zorder=1)
        ax.plot(grid, 1 / (grid + 1), color=MID, lw=0.9, ls=DOT, zorder=1)
        for tau, mk, filled in ((hi, "o", True), (lo, "s", False)):
            ax.axhline(tau, color=INK, lw=0.55, ls=DASH, zorder=2)
            pts = [(m, cov.get(tau, {}).get(key, {}).get(m)) for m in ms]
            pts = [(m, v) for m, v in pts if v is not None and np.isfinite(v)]
            if not pts:
                continue
            for m, v in pts:
                ax.plot([m, m], [tau, v], color=LIGHT, lw=0.7, zorder=2, solid_capstyle="butt")
            ax.plot([m for m, _ in pts], [v for _, v in pts], ls="none", marker=mk, ms=4.8, color=col,
                    mfc=col if filled else "white", mec=col, mew=1.0, zorder=4, clip_on=False)
        ax.set_xlim(ms[0] - 0.45, ms[-1] + 0.45)
        ax.set_ylim(0, 1)
        ax.set_xticks(list(ms))
        ax.set_yticks([lo, 0.25, 0.5, 0.75, hi])
        ax.set_title(title, fontsize=7.8, color=ACCENT if mine else INK, fontweight="bold" if mine else "normal",
                     linespacing=1.05, pad=4)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(ACCENT if mine else MID)
            sp.set_linewidth(1.1 if mine else 0.5)
        ax.tick_params(colors=INK)
        if ax is not axes[0]:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("share of new responses\nbelow the fitted quantile")
    for i, frac in enumerate(("1/2", "2/3", "3/4")):                 # the law, named once, inside the funnel
        if i < len(ms) and ms[i] == i + 1:
            xy = (ms[i] + 0.42, 0.5) if i == 0 else (ms[i], law(hi, ms[i]) - 0.105)
            axes[0].annotate(frac, xy, fontsize=6.3, color=DARK, ha="center", va="center")
    # a rule between the three fits by marginal likelihood and the method
    b0, b1, b3 = axes[0].get_position(), axes[n - 2].get_position(), axes[n - 1].get_position()
    xs = (b1.x1 + b3.x0) / 2
    fig.add_artist(Line2D([xs, xs], [b0.y0 - 0.07, 0.985], color=INK, lw=0.6, ls=DASH))
    fig.text((b0.x0 + b3.x1) / 2, 0.13, "observations of the category, $m$", ha="center", va="center", fontsize=7.5)
    key = [(Line2D([], [], ls="none", marker="o", ms=4.8, color=INK), f"fitted {hi:g} quantile"),
           (Line2D([], [], ls="none", marker="s", ms=4.8, color=INK, mfc="white", mew=1.0), f"fitted {lo:g} quantile"),
           (Line2D([], [], color=INK, lw=0.55, ls=DASH), "nominal level"),
           (Line2D([], [], color=MID, lw=0.9, ls=DOT), "order statistic, $k/(m+1)$")]
    fig.legend([h for h, _ in key], [l for _, l in key], loc="lower center", ncol=4, bbox_to_anchor=(0.535, -0.02),
               handlelength=2.2, columnspacing=1.8)
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ Figure 1, the bands
BAND = (("mode", "Posterior mode"), ("mean", "Posterior mean"), ("hss", "Hockey-stick shrinkage (HSS)"))
# colours of Figure 1: (the fits by marginal likelihood, HSS, the cloud of points)
BAND_PALETTES = {"grey": (INK, ACCENT, MID),                    # black and grey, one colour
                 "red": ("#b3452c", ACCENT, "#9a9a9a"),         # what fails in brick red, what works in blue
                 "slate": ("#5b6770", "#d1670b", "#a6adb3"),    # slate for the fits, orange for HSS
                 "teal": ("#4d4d4d", "#0f7f78", "#a8a8a8")}     # dark grey for the fits, teal for HSS


def fig_band(plt, band, cov, path, png=None, ms=(1, 2, 3, 5), taus=(0.95, 0.05), panels=BAND, ours="hss",
             lib="GPB-FL", fam="FAM", palette="grey"):
    """Figure 1. Three panels in data space and one of coverage, in the same visual language: a solid line for the
    fitted 0.95 quantile, a dashed one for the fitted 0.05 quantile and a shaded band between them.

    band   output of scripts/band_data.py: for a group seen once, the fitted 0.05 and 0.95 quantiles as functions of
           its one residual (band["rules"][level][rule] on band["grid"]), a sample of held-out pairs (first residual,
           second residual) and the share of the second residuals inside each band.
    cov    cov[tau][method][m], share of new responses below the fitted tau-quantile in the experiments: `lib`
           (GPBoost, as fitted) and `fam` (HSS, calibrated). In the last panel the height of a band is the share of
           the new responses between the two fitted quantiles; the band of GPBoost is drawn opaque over that of HSS.
    palette  a key of BAND_PALETTES."""
    from matplotlib.lines import Line2D
    base, mine_col, cloud = BAND_PALETTES[palette]
    hi, lo = max(taus), min(taus)
    x = np.asarray(band["grid"], float)
    pts = np.asarray(band["points"], float)
    n = len(panels)
    fig = plt.figure(figsize=(WIDTH, 2.05))
    gs = fig.add_gridspec(1, n + 2, width_ratios=[1] * n + [0.27, 1], left=0.066, right=0.995, top=0.875,
                          bottom=0.215, wspace=0.07)
    axes = [fig.add_subplot(gs[0, j]) for j in range(n)]
    ylo, yhi = np.quantile(pts[:, 1], [0.004, 0.996])
    pad = 0.06 * (yhi - ylo)

    def frame(ax, col, mine):
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(col if mine else MID)
            sp.set_linewidth(1.1 if mine else 0.5)

    for ax, (key, title) in zip(axes, panels):
        mine = key == ours
        col = mine_col if mine else base
        ax.scatter(pts[:, 0], pts[:, 1], s=1.6, color=cloud, alpha=0.5, lw=0, zorder=1, rasterized=True)
        q_lo, q_hi = np.asarray(band["rules"][f"{lo:g}"][key]), np.asarray(band["rules"][f"{hi:g}"][key])
        ax.fill_between(x, q_lo, q_hi, color=col, alpha=0.20, lw=0, zorder=2)
        ax.plot(x, q_hi, color=col, lw=1.25, zorder=3)
        ax.plot(x, q_lo, color=col, lw=1.25, ls=DASH, zorder=3)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(ylo - pad, yhi + pad)
        ax.set_title(title, fontsize=7.8, color=col, fontweight="bold" if mine else "normal", pad=4)
        ax.text(0.045, 0.955, f"{100 * band['coverage']['band'][key]:.0f}%", transform=ax.transAxes, ha="left", va="top",
                fontsize=10.5, fontweight="bold", color=col, zorder=5)
        ax.text(0.045, 0.80, "inside the band", transform=ax.transAxes, ha="left", va="top", fontsize=6.4, color=col,
                zorder=5)
        frame(ax, col, mine)
        if ax is not axes[0]:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("residual of the second listing")
    b0, b2 = axes[0].get_position(), axes[n - 1].get_position()
    fig.text((b0.x0 + b2.x1) / 2, 0.075, "residual of the first listing", ha="center", va="center", fontsize=7.5)
    key = [(Line2D([], [], color=DARK, lw=1.25), f"fitted {hi:g} quantile"),
           (Line2D([], [], color=DARK, lw=1.25, ls=DASH), f"fitted {lo:g} quantile")]
    axes[0].legend([h for h, _ in key], [l for _, l in key], loc="lower right", fontsize=5.8, handlelength=2.0,
                   borderaxespad=0.3, labelspacing=0.25)
    # the same bands in the experiments, by number of observations: HSS behind, GPBoost as fitted in front
    ax = fig.add_subplot(gs[0, n + 1])
    grid = np.linspace(ms[0], ms[-1], 60)
    ax.plot(grid, grid / (grid + 1), color=MID, lw=0.8, ls=DOT, zorder=5)
    ax.plot(grid, 1 / (grid + 1), color=MID, lw=0.8, ls=DOT, zorder=5)
    for method, col, label in ((fam, mine_col, "HSS"), (lib, base, "GPBoost")):
        line = {}
        for tau in (hi, lo):
            p = [(m, cov.get(tau, {}).get(method, {}).get(m)) for m in ms]
            line[tau] = [(m, v) for m, v in p if v is not None and np.isfinite(v)]
        both = sorted(set(m for m, _ in line[hi]) & set(m for m, _ in line[lo]))
        if not both:
            continue
        up, down = dict(line[hi]), dict(line[lo])
        u, d = [up[m] for m in both], [down[m] for m in both]
        if method == fam:
            ax.fill_between(both, d, u, color=col, alpha=0.20, lw=0, zorder=1)
        else:                                   # opaque, so that the two colours do not mix
            ax.fill_between(both, d, u, color="white", lw=0, zorder=2)
            ax.fill_between(both, d, u, color=col, alpha=0.20, lw=0, zorder=3)
        ax.plot(both, u, color=col, lw=1.25, marker="o", ms=3.2, zorder=6, clip_on=False)
        ax.plot(both, d, color=col, lw=1.25, ls=DASH, marker="o", ms=3.2, mfc="white", zorder=6, clip_on=False)
        if method == fam:
            ax.text(0.5 * (both[-1] + both[-2]), 0.5, label, color=col, fontsize=6.8, fontweight="bold", ha="center",
                    va="center", zorder=7)
        else:
            j = len(both) // 2
            ax.text(both[j] + 0.08, 0.5 * (up[both[j]] + down[both[j]]), label, color=col, fontsize=6.8, ha="center",
                    va="center", zorder=7)
    ax.text(ms[-1], law(hi, ms[-1]) - 0.075, "$k/(m+1)$", color=DARK, fontsize=6.0, ha="right", va="center", zorder=7)
    ax.set_xlim(ms[0] - 0.3, ms[-1] + 0.3)
    ax.set_ylim(0, 1)
    ax.set_xticks(list(ms))
    ax.set_yticks([lo, 0.25, 0.5, 0.75, hi])
    ax.set_title("By number of listings", fontsize=7.8, pad=4)
    ax.set_ylabel("share of new prices\nbelow the fitted quantile", labelpad=2)
    frame(ax, MID, False)
    b = ax.get_position()
    fig.text((b.x0 + b.x1) / 2, 0.075, "listings of the host, $m$", ha="center", va="center", fontsize=7.5)
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ main results, one column
BAR_GREYS = ("#e0e0e0", "#a9a9a9", "#757575", "#2a2a2a")       # light to dark, adjacent steps told apart in print
BAR_EDGE = "#5f5f5f"                                           # hairline that keeps the lightest bars off the paper


def fig_bars(plt, vals, path, png=None, ms=(1, 2, 3, 5), methods=(), ours="FAM", err=None):
    """vals[method][m] = mean reduction of the pinball loss over the pooled predictor (%), by support size.
    methods: (key, label) from the weakest to the strongest competitor; `ours` is drawn last, in the one colour.
    Competitors are greys from light to dark; the value is printed over our bars only."""
    comp = [(k, lab) for k, lab in methods if k != ours and k in vals]
    greys = BAR_GREYS[-len(comp):] if len(comp) <= len(BAR_GREYS) else [LIGHT] * len(comp)
    order = [(k, lab, c) for (k, lab), c in zip(comp, greys)]
    order.append((ours, dict(methods).get(ours, "HSS"), ACCENT))
    n = len(order)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    x = np.arange(len(ms))
    top = 0.0
    for j, (k, lab, col) in enumerate(order):
        y = np.array([vals[k].get(m, np.nan) for m in ms], float)
        pos = x + (j - (n - 1) / 2) * w
        ax.bar(pos, y, w * 0.86, color=col, edgecolor=BAR_EDGE if k != ours else ACCENT, linewidth=0.3, label=lab,
               zorder=3)
        if err and k in err:
            for a, m in zip(pos, ms):
                if m in err[k]:
                    ax.plot([a, a], list(err[k][m]), color=INK if k != ours else "#0c2f5e", lw=0.6, zorder=4)
        if k == ours:
            for a, b in zip(pos, y):
                if np.isfinite(b):
                    ax.annotate(f"{b:.0f}", (a, b), (0, 1.5), textcoords="offset points", ha="center", va="bottom",
                                fontsize=6.3, fontweight="bold", color=INK)
        top = max(top, np.nanmax(y))
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in ms])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(ms) - 0.45)
    ax.set_ylim(0, 1.1 * top)
    ax.set_xlabel("observations of the category, $m$")
    ax.set_ylabel("reduction of the pinball loss\nover the pooled predictor (%)")
    ncol = 3 if n > 4 else n
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=ncol, bbox_to_anchor=(0.55, 1.0),
               handlelength=1.1, handleheight=0.8, columnspacing=1.2)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, top_margin(fig, int(np.ceil(n / ncol)))))
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ Figure 2 (theory)
def fig_family(path, png=None):
    import fig_theory as T
    plt = setup()
    x = np.linspace(-4, 4, 161)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.25))
    members = {0.95: [(1.0, 400.0), (1.0, 20.0), (1.0, 5.0), (300.0, 5.0), (300.0, 1.0)],
               0.5: [(1.0, 400.0), (1.0, 6.0), (1.0, 2.0), (300.0, 5.0), (300.0, 1.0)]}
    looks = [(INK, "-", 0.9), (ACCENT, "-", 1.6), (ACCENT, DASH, 1.3), (MID, "-", 1.1), (MID, DASH, 1.1)]
    for a, tau, tag in ((ax[0], 0.95, "(a)"), (ax[1], 0.5, "(b)")):
        a.axhline(0, color=LIGHT, lw=0.5, zorder=1)
        a.axvline(0, color=LIGHT, lw=0.5, zorder=1)
        s, kap = members[tau][1]
        a.plot(x, np.clip(x, -(1 - tau) * s * kap, tau * s * kap), color=ACCENT, ls=DOT, lw=0.8, zorder=2)
        for (s, kap), (col, ls, lw) in zip(members[tau], looks):
            a.plot(x, T.rule(x, tau, s, kap), color=col, ls=ls, lw=lw, zorder=3, label=rf"$s={s:g},\ \kappa={kap:g}$")
        a.set_xlabel(r"support residual $r_1$")
        a.set_ylabel(r"rule $g(r_1)$")
        a.set_title(rf"{tag} One observation, $\tau={tau:g}$")
        a.set_xlim(-4, 4)
        a.set_ylim(-4, 4)
        a.set_xticks([-4, -2, 0, 2, 4])
        a.set_yticks([-4, -2, 0, 2, 4])
        a.legend(loc="upper left", fontsize=6, handlelength=2.4, borderaxespad=0.1, labelspacing=0.3)
    note = dict(fontsize=6, color=INK, ha="left", arrowprops=dict(arrowstyle="-", color=MID, lw=0.4, shrinkA=1, shrinkB=2))
    ax[0].annotate("order statistic", (2.9, 2.9), (0.6, 3.5), **note)
    ax[0].annotate("hockey sticks", (-3.25, -0.82), (-3.9, 0.45), **note)
    ax[0].annotate("shrunken means", (2.6, 0.78), (1.1, -1.6), **note)
    grid = np.exp(np.linspace(np.log(0.02), np.log(200), 70))
    for tau, ls in zip((0.5, 0.9, 0.95, 0.99), ("-", DASH, DASHDOT, DOT)):
        ax[2].plot(grid, [T.lam(a, tau) for a in grid], color=INK, lw=1.0, ls=ls, label=rf"$\tau={tau:g}$")
    ax[2].set_xscale("log")
    ax[2].set_ylim(0, 1)
    ax[2].set_xlim(0.02, 200)
    ax[2].set_xlabel(r"observations $\times$ prior-to-noise ratio, $n\kappa$")
    ax[2].set_ylabel(r"shrinkage weight $\lambda_n(\kappa)$")
    ax[2].set_title("(c) Weight of the shrunken-mean end")
    ax[2].legend(loc="upper left", fontsize=6, borderaxespad=0.1, labelspacing=0.3)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ Figure 3
def fig_oneshot(plt, curves, path, png=None):
    """curves: list of dict(name, x, q05, q50, q95, slope[, hss]). Dashed: a line of slope `slope` (the rule of a Gaussian
    mixed model) with the offset that fits each level best. hss, when present, is dict(x, q05, q50, q95): the rule of
    HSS for one observation at the three levels (scripts/band_data.py --curves), drawn in the one colour."""
    from matplotlib.lines import Line2D
    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(WIDTH, 2.1 if n <= 3 else 1.95), squeeze=False)
    for ax, c in zip(axes[0], curves):
        x = np.asarray(c["x"], float)
        pad = 0.04 * (x.max() - x.min())
        xx = np.array([x.min(), x.max()])
        for key, lab in (("q95", "0.95"), ("q50", "0.5"), ("q05", "0.05")):
            y = np.asarray(c[key], float)
            off = float(np.median(y - c["slope"] * x))
            ax.plot(xx, off + c["slope"] * xx, color=MID, lw=0.8, ls=DASH, zorder=2)
            ax.plot(x, y, color=INK, lw=0.9, marker="o", ms=2.8, mfc=INK, mec=INK, zorder=3)
            if c.get("hss"):
                ax.plot(c["hss"]["x"], c["hss"][key], color=ACCENT, lw=1.5, zorder=4, alpha=0.95)
            ax.annotate(lab, (x[-1], y[-1]), (5, 0), textcoords="offset points", fontsize=6.5, va="center")
        ax.set_title(c["name"])
        if n <= 3:
            ax.set_xlabel(r"first residual $r_1$ (mean of the decile)")
        ax.set_xlim(xx[0] - pad, xx[1] + (0.13 if n <= 3 else 0.24) * (x.max() - x.min()))
    axes[0, 0].set_ylabel(r"quantiles of a second residual $r_2$")
    key = [(Line2D([], [], color=INK, lw=1.0, marker="o", ms=3.0), "quantile of $r_2$ given $r_1$, by decile of $r_1$"),
           (Line2D([], [], color=MID, lw=0.8, ls=DASH), "rule of a Gaussian mixed model (a line)")]
    if any(c.get("hss") for c in curves):
        key.append((Line2D([], [], color=ACCENT, lw=1.5), "rule learned by HSS"))
    if n > 3:                                   # one label for the row: the panels are too narrow for five
        h = fig.get_figheight()
        fig.text(0.5, 0.20 / h, r"first residual $r_1$ of the category (mean of the decile)", ha="center", va="bottom",
                 fontsize=7.5)
        fig.legend([h_ for h_, _ in key], [l for _, l in key], loc="lower center", ncol=len(key), bbox_to_anchor=(0.5, -0.015),
                   columnspacing=1.6)
        fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.33 / h, 1, 1))
    else:
        fig.legend([h for h, _ in key], [l for _, l in key], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0.07, 1, 1))
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ Figures 4 and 6
def fig_loss(plt, rel, path, png=None, taus=(0.95, 0.05), methods=("OS", "BLUP", "TEB", "2STEP", "FAM"), err=None,
             height=None):
    """rel[dataset][tau][method][m] = 100 * (loss / loss of the pooled predictor - 1). One row per level, one column
    per dataset. err, with the same keys, holds optional (low, high) intervals. A support size without a value in a
    panel (fewer than 200 groups) is marked as such."""
    names = list(rel)
    ms = sorted({m for d in rel.values() for t in d.values() for v in t.values() for m in v})
    x = {m: i for i, m in enumerate(ms)}
    fig, axes = plt.subplots(len(taus), len(names), figsize=(WIDTH, height or (1.5 * len(taus) + 0.6)), squeeze=False)
    for i, tau in enumerate(taus):
        for j, n in enumerate(names):
            ax = axes[i, j]
            ax.axhline(0, color=INK, lw=0.5, zorder=1)
            seen = set()
            for meth in methods:
                vals = rel[n].get(tau, {}).get(meth, {})
                e = (err or {}).get(n, {}).get(tau, {}).get(meth, {})
                keys = sorted(vals)
                seen.update(keys)
                draw(ax, [x[m] for m in keys], [vals[m] for m in keys], meth, err=[e.get(m) for m in keys] if e else None)
            for m in ms:
                if m not in seen:
                    ax.annotate("fewer than\n200 groups", (x[m], 0.5), xycoords=("data", "axes fraction"), ha="center",
                                va="center", fontsize=5.5, color=MID, rotation=90, linespacing=1.1)
            ax.set_xticks(range(len(ms)))
            ax.set_xticklabels([str(m) for m in ms] if i == len(taus) - 1 else [])
            ax.set_xlim(-0.35, len(ms) - 0.65)
            ax.margins(y=0.12)
            if i == 0:
                ax.set_title(n)
            if i == len(taus) - 1:
                ax.set_xlabel("support size $m$")
            if j == 0:
                ax.set_ylabel("loss relative to pooled (%)")
            if j == len(names) - 1:
                strip(ax, f"$\\tau={tau:g}$")
    rows = top_legend(fig, axes, ncol=min(len(methods), 5))          # a second row when there are many methods
    fig.tight_layout(pad=0.3, w_pad=0.9, h_pad=0.8, rect=(0, 0, 0.985, top_margin(fig, rows)))
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ Figure 5
def fig_raw_coverage(plt, cov, path, png=None, taus=(0.05, 0.95), methods=("OS", "MODE_EB", "EB", "TEB", "FAM"),
                     ms=(1, 2, 3, 5, 10)):
    """cov[panel][tau][method][m]: raw coverage, one column per dataset (or design) and one row per level."""
    from matplotlib.lines import Line2D
    names = list(cov)
    fig, axes = plt.subplots(len(taus), len(names), figsize=(0.9 * WIDTH, 1.5 * len(taus) + 0.6), squeeze=False)
    x = np.arange(len(ms))
    for i, tau in enumerate(taus):
        for j, n in enumerate(names):
            ax = axes[i, j]
            ax.axhline(tau, color=INK, lw=0.5, ls=DASH, zorder=1)
            ax.plot(x, [law(tau, m) for m in ms], color=LIGHT, lw=2.6, zorder=1, solid_capstyle="butt")
            for meth in methods:
                draw(ax, x, [cov[n].get(tau, {}).get(meth, {}).get(m) for m in ms], meth)
            ax.set_xticks(x)
            ax.set_xticklabels([str(m) for m in ms] if i == len(taus) - 1 else [])
            ax.set_xlim(-0.35, len(ms) - 0.65)
            ax.set_ylim((0, 0.62) if tau < 0.5 else (0.38, 1.0))
            if i == 0:
                ax.set_title(n)
            if i == len(taus) - 1:
                ax.set_xlabel("support size $m$")
            if j == 0:
                ax.set_ylabel("coverage, no offset")
            if j == len(names) - 1:
                strip(ax, f"$\\tau={tau:g}$")
    extra = [(Line2D([], [], color=LIGHT, lw=2.6), "law $k/(m+1)$"),
             (Line2D([], [], color=INK, lw=0.5, ls=DASH), "nominal level")]
    rows = top_legend(fig, axes, ncol=4, extra=extra)
    fig.tight_layout(pad=0.3, w_pad=0.9, h_pad=0.8, rect=(0, 0, 0.98, top_margin(fig, rows)))
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ Figure 7
def fig_sim(plt, rows, path, png=None, methods=("TEB", "BLUP", "2STEP", "FAM")):
    """rows: list of dict(design, tau, mean={method: excess loss}). Dot plot of the excess loss relative to the
    better of TEB and BLUP in each setting: one panel per level, one row per design, one line of the row per method
    (in the order of the legend), so that markers never hide each other."""
    taus = sorted({r["tau"] for r in rows})
    designs = [d for d in DESIGN_ORDER if any(r["design"] == d for r in rows)]
    designs += sorted({r["design"] for r in rows} - set(designs))
    cell = {(r["design"], r["tau"]): r["mean"] for r in rows}
    width = min(WIDTH, 1.25 + 1.4 * len(taus))
    fig, axes = plt.subplots(1, len(taus), figsize=(width, 0.42 * len(designs) + 0.95), sharex=True, sharey=True,
                             squeeze=False)
    offs = dict(zip(methods, np.linspace(-0.27, 0.27, len(methods))))
    for ax, tau in zip(axes[0], taus):
        for i, d in enumerate(designs):
            if i:
                ax.axhline(i - 0.5, color=LIGHT, lw=0.4, zorder=0)
            mean = cell.get((d, tau))
            if mean is None:
                continue
            ref = min(mean["TEB"], mean["BLUP"])
            for m in methods:
                if m not in mean:
                    continue
                col, mk, filled, _, _, ms, lab, z = STYLE[m]
                v = 100 * (mean[m] / ref - 1)
                ax.plot([0, v], [i + offs[m]] * 2, color=col, lw=1.0 if m == "FAM" else 0.6, zorder=z - 0.5,
                        solid_capstyle="butt")
                ax.plot(v, i + offs[m], ls="none", marker=mk, ms=ms + 0.4, color=col,
                        mfc=col if filled else "white", mec=col, mew=0.8, zorder=z, label=lab, clip_on=False)
        ax.axvline(0, color=INK, lw=0.5, zorder=1)
        ax.set_title(f"$\\tau={tau:g}$")
        ax.set_ylim(len(designs) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
    axes[0, 0].set_yticks(range(len(designs)))
    axes[0, 0].set_yticklabels([DESIGN_LABEL.get(d, d) for d in designs])
    h = fig.get_figheight()
    fig.text(0.5, 0.02 / h, "excess loss relative to the better of TEB and BLUP (%)\n(negative: better than both)",
             ha="center", va="bottom", fontsize=7.5, linespacing=1.15)
    rows = top_legend(fig, axes, ncol=4)
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.30 / h, 1, top_margin(fig, rows)))
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ geometry (theory)
def fig_geometry(path, png=None):
    """Geometry of the rules, for the appendix. Five surfaces over two support residuals and one planar map:
    (a) the mode with a quadratic penalty is a terraced surface: flat at the centers, an order statistic on the ramps;
    (b) with an l1 penalty it is the median of r1, r2 and 0; (c) the posterior mean, a member of the family, is the
    smooth version of (a); (d) its ends: the two order statistics and the shrunken mean; (e) in the conjugate
    location-scale model the Bayes rules at levels tau and 1 - tau are the two sheets of a hyperboloid and the median
    is the plane between them; (f) for one observation the modes are the clipped identities, one per interval [a, a'].
    No experiment is involved."""
    import fig_theory as T
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy import stats
    plt = setup()
    white, grey = (1, 1, 1, 1), (0.85, 0.85, 0.85, 1)

    def ax3(rect, elev=30, azim=-110, zlim=(-4, 4), lim=4, aspect=(1, 1, 0.72), zoom=1.0):
        ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(*zlim)
        ax.set_box_aspect(aspect, zoom=zoom)
        ax.set_axis_off()
        ax.patch.set_visible(False)
        return ax

    def base(ax, lim, z0, at=None):
        sq = np.array([[-lim, -lim], [lim, -lim], [lim, lim], [-lim, lim], [-lim, -lim]])
        ax.plot(sq[:, 0], sq[:, 1], z0, color=MID, lw=0.4, zorder=0)
        for (x, y), lab in (at or {}).items():
            ax.text(x, y, z0, lab, fontsize=7, ha="center", va="center")

    def add(ax, polys, faces, edge=DARK, lw=0.3, zorder=2):
        ax.add_collection3d(Poly3DCollection(polys, facecolors=faces, edgecolors=edge, linewidths=lw, zorder=zorder))

    def folded(ax, g, f, flat=white, slope=grey, **kw):
        """Piecewise-linear surface on a square grid; a cell crossed by a fold along the diagonal is split in two."""
        polys, faces = [], []
        for i in range(len(g) - 1):
            for j in range(len(g) - 1):
                x0, x1, y0, y1 = g[i], g[i + 1], g[j], g[j + 1]
                z = {(x, y): f(x, y) for x in (x0, x1) for y in (y0, y1)}
                planar = abs(z[x0, y0] + z[x1, y1] - z[x1, y0] - z[x0, y1]) < 1e-12
                cells = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]] if planar else \
                    [[(x0, y0), (x1, y0), (x1, y1)], [(x0, y0), (x1, y1), (x0, y1)]]
                for c in cells:
                    zs = [z[q] for q in c]
                    polys.append([(q[0], q[1], zz) for q, zz in zip(c, zs)])
                    faces.append(flat if max(zs) - min(zs) < 1e-12 else slope)
        add(ax, polys, faces, **kw)

    def diagonal(ax, f, lim=4.0, step=0.5, face=white, **kw):
        """Smooth surface drawn with mesh lines along r1 + r2 = const and r1 - r2 = const, the axes of symmetry."""
        n = int(round(lim / step))
        polys = []
        for i in range(-n, n):
            for j in range(-n, n):
                inside = [c for c in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)) if abs(c[0]) + abs(c[1]) <= n]
                if len(inside) >= 3:
                    xy = [((a + b) * step, (a - b) * step) for a, b in inside]
                    polys.append([(x, y, f(x, y)) for x, y in xy])
        add(ax, polys, [face] * len(polys), **kw)

    def title(ax, text):
        ax.text2D(0.5, 0.94, text, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8)

    fig = plt.figure(figsize=(WIDTH, 4.55))
    wide, high, h = 0.37, 0.52, 2.0
    cell = lambda c, r: [c * 0.33 - 0.025, 0.47 - r * 0.485, wide, high]     # noqa: E731
    g = np.linspace(-4, 4, 17)
    tag = dict(fontsize=6.5, ha="center", va="center", zorder=10)
    near = {(0, -4.9): "$r_1$", (-4.9, 0): "$r_2$"}

    ax = ax3(cell(0, 0))                                              # (a) quadratic penalty, tau = 1/2, h = 2
    base(ax, 4, -4, near)
    folded(ax, g, lambda x, y: float(np.clip(min(x, y), 0, h) + np.clip(max(x, y), -h, 0)))
    for (x, y, z), lab in (((-3, -3, -2), r"$\mu_2$"), ((-2.4, 2.4, 0), r"$\mu_1$"), ((2.4, -2.4, 0), r"$\mu_1$"),
                           ((3, 3, 2), r"$\mu_0$")):
        ax.text(x, y, z, lab, **tag)
    title(ax, "(a) Mode, quadratic penalty")

    ax = ax3(cell(1, 0))                                              # (b) l1 penalty: the median of r1, r2 and 0
    base(ax, 4, -4, near)
    folded(ax, g, lambda x, y: float(max(min(x, y), 0) + min(max(x, y), 0)))
    ax.text(-2.4, 2.4, 0, "0", **tag)
    ax.text(2.4, -2.4, 0, "0", **tag)
    title(ax, "(b) Mode, $\\ell_1$ penalty")

    ax = ax3(cell(2, 0))                                              # (c) a member: same h, sigma = 1/2, s = 1
    base(ax, 4, -4, near)
    gx, gy = np.meshgrid(g, g)
    gz = np.array([[T.post_mean([x, y], 0.5, 0.5, 1.0) for x in g] for y in g])
    ax.plot_surface(gx, gy, gz, rstride=1, cstride=1, color=white, edgecolor=ACCENT, linewidth=0.3, shade=False,
                    antialiased=True, zorder=2)
    title(ax, "(c) Posterior mean: a member of the family")

    x0, y0, _, _ = cell(0, 1)                                         # (d) the ends, three small surfaces
    g2 = np.linspace(-3, 3, 9)
    ends = ((lambda x, y: float(min(x, y)), "$r_{(1)}$", "$\\sigma\\to0$"),
            (lambda x, y: 0.3 * (x + y), "$\\lambda\\,\\bar r$", "$s\\to\\infty$"),
            (lambda x, y: float(max(x, y)), "$r_{(2)}$", "$\\sigma\\to0$"))
    for k, (f, lab, how) in enumerate(ends):
        a2 = ax3([x0 - 0.012 + k * 0.094, y0 + 0.05, 0.19, 0.33], lim=3, zlim=(-3, 3), aspect=(1, 1, 0.8), zoom=0.62)
        base(a2, 3, -3)
        folded(a2, g2, f, flat=white if k == 1 else grey, slope=white if k == 1 else grey)
        a2.text2D(0.5, 0.13, lab, transform=a2.transAxes, ha="center", fontsize=7)
        a2.text2D(0.5, 0.03, how, transform=a2.transAxes, ha="center", fontsize=6.3, color=DARK)
    fig.text(x0 + 0.165, y0 + high * 0.94, "(d) Ends of the family", ha="center", va="bottom", fontsize=7.8)

    a, b, gam, tau = 4.0, 3.0, 1.0, 0.95                              # (e) conjugate location-scale model, m = 2
    lam = 2 * gam / (1 + 2 * gam)
    t = stats.t.ppf(tau, 2 * a + 2)

    def spread(x, y):
        rb, ss = 0.5 * (x + y), 0.5 * (x - y) ** 2
        return t * np.sqrt((1 + lam / 2) * (2 * b + ss + 2 * (1 - lam) * rb ** 2) / (2 * a + 2))

    px = cell(1, 1)
    ax = ax3([px[0] + 0.005, px[1], px[2], px[3]], elev=14, azim=-58, zlim=(-7, 9), aspect=(1, 1, 0.95))
    base(ax, 4, -7, {(0, -4.9): "$r_1$", (4.9, 0): "$r_2$"})
    diagonal(ax, lambda x, y: lam * 0.5 * (x + y) - spread(x, y), zorder=1)
    diagonal(ax, lambda x, y: lam * 0.5 * (x + y), face=(0.93, 0.93, 0.93, 1), edge=LIGHT, zorder=2)
    diagonal(ax, lambda x, y: lam * 0.5 * (x + y) + spread(x, y), zorder=3)
    d = np.linspace(-4, 4, 81)
    ax.plot(d, d, lam * d + spread(d, d), color=INK, lw=1.1, zorder=4)
    for z, lab in ((lam * 4 + spread(4, 4), f"$\\tau={tau:g}$"), (lam * 4, "median"), (lam * 4 - spread(4, 4), f"$\\tau={1 - tau:g}$")):
        ax.text(4.5, 4.5, z, lab, fontsize=6.3, ha="left", va="center", zorder=10)
    title(ax, "(e) Bayes rules, location–scale model")

    ax = fig.add_axes([0.775, 0.085, 0.215, 0.31])                    # (f) one observation: the intervals [a, a']
    squash = lambda x: x / (1 + np.abs(x))                            # noqa: E731
    ax.fill([-1, -1, 1], [-1, 1, 1], color=(0.94, 0.94, 0.94), lw=0)
    hs = np.exp(np.linspace(-5, 7, 240))
    for p in (0.05, 0.25, 0.5, 0.75, 0.95):
        ax.plot(squash(-(1 - p) * hs), squash(p * hs), color=MID, lw=0.5)
    ax.plot([-1, -1, 1, -1], [-1, 1, 1, -1], color=INK, lw=0.6)
    ax.plot([-1], [1], marker="o", ms=3.5, color=INK, clip_on=False, zorder=5)
    ax.plot([0], [0], marker="o", ms=2.2, color=INK, mfc="white", mew=0.6, zorder=5)
    small = dict(fontsize=6.3, ha="center", va="center")
    tiny = dict(fontsize=5.6, ha="center", va="center", color=DARK)
    ax.annotate("order statistic", (-1, 1), (-0.93, 1.1), fontsize=6.3, ha="left", va="bottom", annotation_clip=False)
    ax.text(0.42, 0.9, r"$\max(r,a)$", **small)
    ax.text(-0.9, -0.42, r"$\min(r,a')$", rotation=90, **small)
    ax.text(0.2, -0.02, "constants (pooled)", rotation=45, rotation_mode="anchor", **small)
    ax.text(-0.36, 0.86, "$p=0.95$", **tiny)
    ax.text(-0.83, 0.22, "$p=0.05$", rotation=78, **tiny)
    ax.text(0.5, 0.72, "$p>1$", **tiny)
    ax.text(-0.6, -0.33, "$p<0$", **tiny)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1])
    ax.set_xticklabels(["$-\\infty$", "0", "$+\\infty$"])
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["$-\\infty$", "0", "$+\\infty$"])
    ax.set_xlabel("lower end $a$", labelpad=1)
    ax.set_ylabel("upper end $a'$", labelpad=0)
    fig.text(0.865, 0.47 - 0.485 + high * 0.94, "(f) One observation: clipped identities", ha="center", va="bottom",
             fontsize=7.8)
    save(fig, path, png)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ provisional data
def proto_oneshot():
    out = []
    for key, name in (("airbnb", "Airbnb (proxy)"), ("vehicles", "Vehicles"), ("rossmann", "Rossmann")):
        txt = open(os.path.join(PROTO, "datos_reales", f"oneshot_{key}.txt")).read()
        slope = float(re.search(r"slope w = ([0-9.]+)", txt).group(1))
        rows = re.findall(r"^\s+\d+\s+\|\s+([-+0-9.]+) \|\s+([-+0-9.]+)\s+([-+0-9.]+)\s+([-+0-9.]+) \|", txt, flags=re.M)
        a = np.array(rows, float)
        out.append(dict(name=name, x=a[:, 0], q05=a[:, 1], q50=a[:, 2], q95=a[:, 3], slope=slope))
    return out


def proto_loss(min_groups=200):
    alias = {"OS": "OS", "MODE": "MODE", "TEB": "TEB", "BLUP": "BLUP", "2STEP": "2STEP", "SEL": "FAM"}
    rel = {}
    for key, name in (("airbnb", "Airbnb (proxy)"), ("vehicles", "Vehicles"), ("rossmann", "Rossmann")):
        rel[name] = {}
        for tau in (0.05, 0.5, 0.95):
            d = json.load(open(os.path.join(PROTO, "datos_reales", f"{key}_{tau}.json")))
            cell = rel[name].setdefault(tau, {})
            for m, v in d["by_m"].items():
                if v["groups"] < min_groups:
                    continue
                for src, dst in alias.items():
                    cell.setdefault(dst, {})[int(m)] = 100 * (v["loss"][src] / v["loss"]["pooled"] - 1)
    return rel


def proto_sim():
    rows = json.load(open(os.path.join(PROTO, "simulacion", "resumen_familia_vs_teb_blup_dospasos.json")))
    return [dict(design=r["design"], tau=r["tau"],
                 mean={"TEB": r["TEB"], "BLUP": r["BLUP"], "2STEP": r["twostep"], "FAM": r["gTEB"]}) for r in rows]


def sim_coverage():
    path = os.path.join(ROOT, "figures", "provisional", "sim_coverage.json")
    if not os.path.exists(path):
        return None
    label = {"normal": "Simulation: normal", "group_scale": "Simulation: group scale", "skewed": "Simulation: skewed"}
    cov = {}
    for r in json.load(open(path)):
        cell = cov.setdefault(label[r["design"]], {}).setdefault(r["tau"], {})
        for m, d in r["by_m"].items():
            for meth, v in d["cov"].items():
                cell.setdefault(meth, {})[int(m)] = v
    return cov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", default=None, help="also write PNG previews to this folder")
    a = ap.parse_args()
    out = os.path.join(ROOT, "figures", "provisional")
    os.makedirs(out, exist_ok=True)
    fig_family(os.path.join(ROOT, "figures", "fig_family.pdf"), a.png)
    fig_geometry(os.path.join(ROOT, "figures", "fig_geometry.pdf"), a.png)
    plt = setup()
    fig_oneshot(plt, proto_oneshot(), os.path.join(out, "fig_oneshot_prov.pdf"), a.png)
    rel = proto_loss()
    fig_loss(plt, rel, os.path.join(out, "fig_loss_by_m_prov.pdf"), a.png)
    fig_loss(plt, rel, os.path.join(out, "fig_loss_by_m_full_prov.pdf"), a.png, taus=(0.05, 0.5, 0.95),
             methods=("OS", "MODE", "BLUP", "TEB", "2STEP", "FAM"))
    fig_sim(plt, proto_sim(), os.path.join(out, "fig_sim_prov.pdf"), a.png)
    cov = sim_coverage()
    if cov is None:
        print("sim_coverage.json not found: run scripts/prov_sim_coverage.py for Figures 1 and 5")
    else:
        fig_coverage(plt, cov["Simulation: group scale"], os.path.join(out, "fig1_coverage_prov.pdf"), a.png)
        fig_raw_coverage(plt, cov, os.path.join(out, "fig_raw_coverage_prov.pdf"), a.png)
    print("written to", out)


if __name__ == "__main__":
    main()
