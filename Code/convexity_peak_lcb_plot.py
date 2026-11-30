'''
Plots the results of convexity_peak_lcb_simulation.py: mean stopping time (log scale) of S1, S2, PEAK and the LCB
method, with one row per gap between the two halves of the strata. Shaded bands are +/- 2 standard errors of the mean.
A hollow marker means that some replicates did not reject within the budget of draws (dashed line), so the mean is a
lower bound. S1 and S2 keep the colors they have in convexity_cost_plot.py; the two competitors are in grays.

Usage (from Code/):
    python convexity_peak_lcb_plot.py [--prefix convexity_peak_lcb]
Reads ../Results/<prefix>_summary.csv and writes two figures to ../Results, each as .pdf and .png:
    <prefix>_stopping_times       against the global mean mu, one column per number of strata K
    <prefix>_stopping_times_by_K  against K, one column per mu
'''
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Results")
#label, color, marker, line style
METHODS = {
    "s1_kelly_ref": ("S1: Kelly fraction at the lagged minimizer", "#eb6834", "s", "-"),
    "s2_taylor_ref": ("S2: AGRAPA fraction at the lagged minimizer", "#1baf7a", "^", "-"),
    "peak": ("PEAK (Cho, Gan, and Kallus 2024)", "#52514e", "D", "--"),
    "lcb": ("LCB: Sidak-combined lower confidence bounds", "#8f8e88", "o", ":"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GAP_LABEL = lambda gap: "no gap (all strata at $\\mu$)" if gap == 0 else f"gap {gap:g} (halves at $\\mu \\mp$ {gap / 2:g})"


def panel(ax, d, x, budget):
    for method, (label, color, marker, ls) in METHODS.items():
        m = d[d.method == method].sort_values(x)
        if m.empty:
            continue
        ax.fill_between(m[x], np.maximum(m.mean_tau - 2 * m.se_tau, 1), m.mean_tau + 2 * m.se_tau, color = color,
            alpha = 0.12, linewidth = 0)
        ax.plot(m[x], m.mean_tau, color = color, linestyle = ls, linewidth = 1.5)
        full, cens = m[m.censored == 0], m[m.censored > 0]
        ax.plot(full[x], full.mean_tau, linestyle = "none", marker = marker, markersize = 5, color = color,
            markeredgecolor = "white", markeredgewidth = 0.8)
        ax.plot(cens[x], cens.mean_tau, linestyle = "none", marker = marker, markersize = 5, markerfacecolor = "white",
            markeredgecolor = color, markeredgewidth = 1.2)
    ax.axhline(budget, color = MUTED, linestyle = (0, (4, 3)), linewidth = 0.8)
    ax.set_yscale("log")
    ax.grid(True, which = "major", color = GRID, linewidth = 0.6)
    ax.set_axisbelow(True)


def figure(summary, x, columns, column_label, x_label, name):
    gaps = sorted(summary.gap.unique())
    budget = summary.max_draws.max()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(gaps), len(columns), figsize = (2.15 * len(columns) + 0.6, 2.4 * len(gaps) + 1.0),
        sharex = True, sharey = True, squeeze = False)
    col_key = "K" if x == "mu" else "mu"
    for col, value in enumerate(columns):
        for row, gap in enumerate(gaps):
            ax = axes[row, col]
            panel(ax, summary[(summary[col_key] == value) & (summary.gap == gap)], x, budget)
            if row == 0:
                ax.set_title(column_label(value), fontsize = 10)
            if col == 0:
                ax.set_ylabel(GAP_LABEL(gap), fontsize = 9)
    lo = max(1, summary.mean_tau.min() / 1.5)
    ticks = [t for t in [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000] if lo <= t <= budget * 1.5]
    axes[0, 0].set_ylim(lo, budget * 1.5)
    axes[0, 0].yaxis.set_major_locator(FixedLocator(ticks))
    axes[0, 0].yaxis.set_minor_locator(NullLocator())
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if x == "K":
        axes[0, 0].set_xscale("log")
        axes[0, 0].xaxis.set_major_locator(FixedLocator(sorted(summary.K.unique())))
        axes[0, 0].xaxis.set_minor_locator(NullLocator())
        axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        axes[0, 0].xaxis.set_major_locator(FixedLocator(sorted(summary.mu.unique())))
        axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".rstrip("0")))
    handles = [Line2D([], [], color = c, marker = mk, linestyle = ls, linewidth = 1.5, markersize = 5,
        markeredgecolor = "white", markeredgewidth = 0.8, label = lab) for lab, c, mk, ls in METHODS.values()]
    handles += [Line2D([], [], color = MUTED, marker = "o", linestyle = "none", markerfacecolor = "white",
            markersize = 5, label = "some replicates hit the budget (mean is a lower bound)"),
        Line2D([], [], color = MUTED, linestyle = (0, (4, 3)), linewidth = 0.8,
            label = f"budget: about {round(budget, -2):,.0f} total draws")]
    ncol = 2 if fig.get_figwidth() >= 8 else 1
    fig.legend(handles = handles, loc = "upper center", ncol = ncol, frameon = False, bbox_to_anchor = (0.5, 1.0))
    fig.supxlabel(x_label, fontsize = 9)
    fig.supylabel("mean stopping time (total draws, log scale)", fontsize = 9)
    fig.tight_layout(rect = (0, 0, 1, 1 - (0.85 if ncol == 2 else 1.4) / fig.get_figheight()))
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(RESULTS, f"{name}.{ext}"), dpi = 200)
    plt.close(fig)
    print(f"wrote {name}.pdf and .png to", os.path.abspath(RESULTS))


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", default = "convexity_peak_lcb")
    parser.add_argument("--in-dir", default = RESULTS)
    args = parser.parse_args()
    summary = pd.read_csv(os.path.join(args.in_dir, args.prefix + "_summary.csv"))
    figure(summary, "mu", sorted(summary.K.unique()), lambda K: f"K = {K}",
        r"global mean $\mu$ (equal stratum weights, $\eta_0 = 1/2$)", args.prefix + "_stopping_times")
    figure(summary, "K", sorted(summary.mu.unique()), lambda mu: f"$\\mu$ = {mu:g}",
        "number of strata K (log scale)", args.prefix + "_stopping_times_by_K")


if __name__ == "__main__":
    main()
