'''
LaTeX table of the results of convexity_peak_lcb_simulation.py: mean stopping time of S1, S2, PEAK and the LCB method,
one row per (mu, K), with equal stratum means on the left and polarized stratum means on the right. The caption's
standard-error range and type I error rates are computed from the summaries. Needs booktabs.

Usage (from Code/):
    python convexity_peak_lcb_table.py [--prefix convexity_peak_lcb] [--cite-key cho2024peeking]
Reads ../Results/<prefix>_summary.csv and ../Results/<prefix>_null_summary.csv, and writes
../Results/<prefix>_table.tex.
'''
import os
import argparse
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Results")
METHODS = {"s1_kelly_ref": "S1", "s2_taylor_ref": "S2", "peak": "PEAK", "lcb": "LCB"}


def number(x):
    return f"{x:,.0f}".replace(",", "{,}")


def share(p):
    return "none" if p == 0 else f"at most {100 * p:.0f}\\%"


def cell(row, cap):
    #every replication censored: the stopping time exceeds the cap
    return f"$>${number(cap)}" if row.censored == 1 else number(row.mean_tau)


def table(summary, null, cite_key):
    gaps = sorted(summary.gap.unique())
    assert len(gaps) == 2 and gaps[0] == 0, "expects one design with no gap and one with a gap"
    gap = gaps[1]
    cap = round(summary.max_draws.min(), -3)
    s = summary.set_index(["mu", "K", "gap", "method"])
    if (summary.censored.between(0, 1, inclusive = "neither")).any():
        raise ValueError("some designs are partially censored; the table only marks fully censored ones")
    uncensored = summary[summary.censored == 0]
    rel_se = uncensored.se_tau / uncensored.mean_tau
    reject = 1 - null.groupby("method").censored.min()
    lines = [r"\begin{table}[t]", r"  \centering\small",
        r"  \caption{Expected number of draws until rejecting $H_0\colon\sum_k w_k\mu_k\le1/2$ at level $\alpha=5\%$, for $K$",
        r"  strata with equal weights $w_k=1/K$ and $\mathrm{Beta}(4\mu_k,4(1-\mu_k))$ populations with global mean $\mu$:",
        rf"  either every stratum has mean $\mu$, or half the strata have mean $\mu-{gap / 2:g}$ and half $\mu+{gap / 2:g}$.",
        r"  Draws are with replacement and strata are sampled by round robin; every method sees the same data, and there are",
        rf"  {summary.reps.iloc[0]} replications per design.  S1 and S2: the UI-TS with the null-free Kelly and AGRAPA fractions at",
        r"  the previous minimizing null (capped at $0.9$, with a burn-in of two draws per stratum), minimized over the null by",
        rf"  water-filling.  PEAK: the average of the strata's PEAK capital processes \citep{{{cite_key}}} with $c=0.26$,",
        r"  minimized exactly over the composite null.  LCB: betting lower confidence bounds in each stratum with AGRAPA bets",
        r"  at the \v{S}id\'ak-corrected level $1-(1-\alpha)^{1/K}$, combined as $\sum_k w_k\mathrm{LCB}_k$.  Runs are",
        rf"  capped at $K\lceil {number(cap)}/K\rceil$ draws; $>${number(cap)} means that no replication rejected within the cap,",
        rf"  and no other run reached it.  Standard errors are at most {100 * rel_se.max():.0f}\% of the mean (median",
        rf"  {100 * rel_se.median():.0f}\%).  With $\mu=1/2$ (the null true), $K\in\{{{','.join(str(K) for K in sorted(null.K.unique()))}\}}$",
        rf"  and a cap of {number(round(null.max_draws.min(), -3))} draws, S1 and S2 rejected in at most"
        rf" {100 * max(reject.s1_kelly_ref, reject.s2_taylor_ref):.0f}\% of replications,",
        rf"  and PEAK and LCB in {share(max(reject.peak, reject.lcb))}.}}",
        r"  \label{tab:peak_lcb}",
        r"  \begin{tabular}{rrrrrrrrrr}", r"  \toprule",
        rf"   & & \multicolumn{{4}}{{c}}{{equal stratum means}} & \multicolumn{{4}}{{c}}{{stratum means $\mu\mp{gap / 2:g}$}}\\",
        r"  \cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        "  $\\mu$ & $K$ & " + " & ".join(list(METHODS.values()) * 2) + r"\\", r"  \midrule"]
    mus, Ks = sorted(summary.mu.unique()), sorted(summary.K.unique())
    for i, mu in enumerate(mus):
        for j, K in enumerate(Ks):
            cells = [cell(s.loc[(mu, K, g, m)], cap) for g in gaps for m in METHODS]
            lines.append(f"  {f'{mu:.2f}' if j == 0 else ''} & {K} & " + " & ".join(cells) + r"\\")
        if i < len(mus) - 1:
            lines.append(r"  \addlinespace")
    lines += [r"  \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", default = "convexity_peak_lcb")
    parser.add_argument("--cite-key", default = "cho2024peeking", help = "BibTeX key of Cho, Gan, and Kallus (2024)")
    parser.add_argument("--in-dir", default = RESULTS)
    args = parser.parse_args()
    summary = pd.read_csv(os.path.join(args.in_dir, args.prefix + "_summary.csv"))
    null = pd.read_csv(os.path.join(args.in_dir, args.prefix + "_null_summary.csv"))
    path = os.path.join(args.in_dir, args.prefix + "_table.tex")
    open(path, "w").write(table(summary, null, args.cite_key))
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    main()
