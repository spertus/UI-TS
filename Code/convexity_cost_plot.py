'''
Plots the results of convexity_cost_simulation.py: mean stopping time against mu, one column per distribution of the
strata and one row per gap between the stratum means, with one line per method. Shaded bands are +/- 2 standard
errors of the mean. The y axis is logarithmic, and shared within each column.

Usage (from Code/):
    python convexity_cost_plot.py
Reads ../Results/convexity_cost_summary.csv and writes two figures to ../Results, each as .pdf and .png:
    convexity_cost_stopping_times         all three methods
    convexity_cost_stopping_times_agrapa  the two AGRAPA-type bets only: AGRAPA at every null (banded) and S2, which
                                          bets the same AGRAPA fraction, but only at the lagged minimizer (convexifying)
'''
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Results")

#methods in plotting order: label, color, marker
METHODS = {
    "agrapa_adaptive": ("AGRAPA at every null (banded)", "#2a78d6", "o"),
    "s1_kelly_ref": ("S1: Kelly fraction at the lagged minimizer", "#eb6834", "s"),
    "s2_taylor_ref": ("S2: AGRAPA fraction at the lagged minimizer", "#1baf7a", "^"),
}
FAMILIES = {"bernoulli": "Bernoulli strata", "beta": r"Beta$(4\mu_k, 4(1-\mu_k))$ strata"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

def plot(summary, methods, name):
    gaps = sorted(summary.gap.unique())
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(gaps), len(FAMILIES), figsize = (7, 2.1 * len(gaps) + 0.6), sharex = True,
        sharey = "col", squeeze = False)
    for col, (family, family_label) in enumerate(FAMILIES.items()):
        for row, gap in enumerate(gaps):
            ax = axes[row, col]
            for method in methods:
                label, color, marker = METHODS[method] #each method keeps its color and marker in every figure
                d = summary[(summary.family == family) & (summary.gap == gap) & (summary.method == method)]
                d = d.sort_values("mu")
                ax.fill_between(d.mu, d.mean_tau - 2 * d.se_tau, d.mean_tau + 2 * d.se_tau, color = color,
                    alpha = 0.15, linewidth = 0)
                ax.plot(d.mu, d.mean_tau, color = color, marker = marker, markersize = 5, linewidth = 1.5,
                    markeredgecolor = "white", markeredgewidth = 0.8, label = label)
            ax.set_yscale("log")
            ax.grid(True, which = "major", color = GRID, linewidth = 0.6)
            ax.set_axisbelow(True)
            ax.text(0.97, 0.94, f"gap = {gap:g}", transform = ax.transAxes, ha = "right", va = "top", color = MUTED)
            if row == 0:
                ax.set_title(family_label, fontsize = 10)
        lo, hi = axes[0, col].get_ylim()
        ticks = [t for t in [10, 20, 50, 100, 200, 500, 1000, 2000, 5000] if lo <= t <= hi]
        for ax in axes[:, col]:
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0, 0].set_xticks(sorted(summary.mu.unique()))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.supxlabel(r"$\mu$ (stratum means $\mu \mp$ gap / 2)", fontsize = 9)
    fig.supylabel("mean stopping time (draws, log scale)", fontsize = 9)
    fig.legend(handles, labels, loc = "upper center", ncol = 1, frameon = False, bbox_to_anchor = (0.5, 1.0))
    fig.tight_layout(rect = (0, 0, 1, 1 - (0.18 * len(methods) + 0.01) / fig.get_figheight()))
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(RESULTS, f"{name}.{ext}"), dpi = 200)
    plt.close(fig)
    print(f"wrote {name}.pdf and .png to", os.path.abspath(RESULTS))

def main():
    summary = pd.read_csv(os.path.join(RESULTS, "convexity_cost_summary.csv"))
    plot(summary, list(METHODS), "convexity_cost_stopping_times")
    plot(summary, ["agrapa_adaptive", "s2_taylor_ref"], "convexity_cost_stopping_times_agrapa")

if __name__ == "__main__":
    main()
