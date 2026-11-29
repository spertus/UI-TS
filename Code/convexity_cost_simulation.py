'''
The cost of convexifying bets: S1 against fully eta-adaptive AGRAPA, with the same stratum selection (round robin).

K = 2 strata, equal weights, global null eta_0 = 1/2, sampling with replacement. Each replicate draws one dataset,
and every method is run on that same dataset (common random numbers), so the differences are paired. The outcome is
the stopping time: the number of draws until the UI-TS reaches 1/alpha.

Methods (the first three run by default; choose with --methods):
    s1_kelly_ref    S1: the null-free predictable Kelly fraction at the lagged minimizer (the estimated least-favorable
                    null), lambda_ki(eta) = c_ki / eta, minimized over C by water-filling (waterfill_uits). Convexifying.
    s2_taylor_ref   S2: the AGRAPA (Taylor) fraction evaluated once at the lagged minimizer and applied at every null
                    (waterfill_uits). Also convexifying. Comparing it with agrapa_adaptive holds the form of the bet fixed,
                    so the difference is the cost of convexifying alone.
    agrapa_adaptive AGRAPA at every intersection null: a separate, approximately Kelly-optimal bet for each eta in C
                    (Bets.agrapa). This is not convex in eta, so it is minimized over a grid of bands along C
                    (banded_uits); each band uses the AGRAPA bets at its largest eta, which is valid at every eta in the
                    band, and is minimized at its two endpoints, which is exact because the log I-TSM with fixed bets is
                    concave along the band. The grid approaches the fully adaptive AGRAPA UI-TS as --n-bands grows.
    agrapa_adaptive_inner
                    the same as agrapa_adaptive, but with the running maximum inside the minimum,
                    min_eta max_{j <= t} M_j(eta) (the default of banded_uits). Water-filling cannot do this for S1/S2,
                    so it is not the like-for-like comparison; it shows how much the inner running maximum adds.
                    (In checks on these designs it changed the log UI-TS by up to 8 but never the stopping time.)

The first three use the same UI-TS, min_eta M_t(eta), and stop at its first crossing of 1/alpha, which is also the first
crossing of max_{j <= t} min_eta M_j(eta) (waterfill_uits(running_max = "outer")).
Bets are capped at the same fraction for every method: c_max / eta (S1, S2) and c / (eta + 1e-5) with c = c_max (AGRAPA).
The first S1/S2 bet in each stratum is 0; AGRAPA's first bet uses its prior mean 1/2 and SD 1/4 (setting it to 0
instead changed AGRAPA's stopping times little in checks). S1/S2 use the reference null (eta_0, eta_0) until every
stratum has --n-burn draws (default 2), then the lagged minimizer.
Why S1 can stop sooner than AGRAPA at every null is explained, with diagnostics, in convexity_diagnostics/README.md.
The banded AGRAPA UI-TS with 200 bands matches a brute-force minimum over 1001 points of C (with exact AGRAPA bets
at each point) to within 0.3 on the log scale; stopping times change by at most a few draws from 100 to 400 bands.

Strata are Beta(4 mu_k, 4 (1 - mu_k)) (as in experiment F of the convexity note) or Bernoulli(mu_k), with means
mu_k = mu -/+ gap / 2. Each replicate is run on the first m draws per stratum for m = n_start, 2 n_start, ...
until the UI-TS crosses or m reaches n_max. This gives the same stopping time as running all n_max draws, because the
bets and the round-robin selections are predictable. Replicates that never cross are recorded at 2 n_max draws, with
censored = True.

Usage:
    python convexity_cost_simulation.py                        # 100 replicates per design, about 3 hours on 9 cores
    python convexity_cost_simulation.py --reps 5 --mus 0.6 0.7  # quick check
Writes convexity_cost_results.csv (one row per design, replicate, and method) and convexity_cost_summary.csv to --out-dir.
'''
import os
#one numpy thread per worker process: the arrays are small, and the workers already use all the cores
for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_var, "1")
import argparse
import itertools
import time
import warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
from utils import Bets, Allocations, banded_uits, construct_eta_bands, waterfill_uits

warnings.filterwarnings("ignore", category = RuntimeWarning)

METHODS = ["s1_kelly_ref", "s2_taylor_ref", "agrapa_adaptive", "agrapa_adaptive_inner"]
BETA_CONCENTRATION = 4
ETA_0 = 0.5
N_STRATA = np.array([1, 1]) #with replacement, only the stratum weights w = N / sum(N) matter


def draw(rng, family, mu, n):
    if family == "beta":
        return rng.beta(BETA_CONCENTRATION * mu, BETA_CONCENTRATION * (1 - mu), n)
    if family == "bernoulli":
        return (rng.random(n) < mu).astype(float)
    raise ValueError("family must be 'beta' or 'bernoulli'")


def log_uits_path(method, x, bands, c_max, n_burn = 2):
    '''the log UI-TS after t = 0, 1, ..., sum_k len(x[k]) draws, for one method'''
    if method in ["s1_kelly_ref", "s2_taylor_ref"]:
        strategy = "kelly_ref" if method == "s1_kelly_ref" else "taylor_ref"
        return waterfill_uits(x, N_STRATA, Allocations.round_robin, strategy = strategy, eta_0 = ETA_0, c_max = c_max,
            running_max = "none", n_burn = n_burn)[0]
    agrapa = lambda x_, eta_: Bets.agrapa(x_, eta_, c = c_max)
    return banded_uits(x, N_STRATA, bands, agrapa, allocation_func = Allocations.round_robin,
        running_max = (method == "agrapa_adaptive_inner"))[0]


def stopping_time(method, x, bands, c_max, threshold, n_start, n_burn = 2):
    '''first t with log UI-TS >= threshold, using prefixes of length n_start, 2 n_start, ... (None if it never crosses)'''
    n_max = len(x[0])
    m = min(n_start, n_max)
    while True:
        path = log_uits_path(method, [x_k[0:m] for x_k in x], bands, c_max, n_burn)
        crossed = np.flatnonzero(path >= threshold)
        if crossed.size > 0:
            return int(crossed[0])
        if m == n_max:
            return None
        m = min(2 * m, n_max)


def run_replicate(task):
    design_id, family, mu, gap, rep, args = task
    rng = np.random.default_rng([args["seed"], design_id, rep])
    mus = (mu - gap / 2, mu + gap / 2)
    x = [draw(rng, family, mu_k, args["n_max"]) for mu_k in mus]
    bands = construct_eta_bands(ETA_0, N_STRATA / np.sum(N_STRATA), n_bands = args["n_bands"])
    threshold = np.log(1 / args["alpha"])
    rows = []
    for method in args["methods"]:
        start = time.perf_counter()
        tau = stopping_time(method, x, bands, args["c_max"], threshold, args["n_start"], args["n_burn"])
        rows.append(dict(family = family, mu = mu, gap = gap, mu_1 = mus[0], mu_2 = mus[1], rep = rep, method = method,
            tau = tau if tau is not None else 2 * args["n_max"], censored = tau is None,
            seconds = time.perf_counter() - start))
    return rows


def summarize(results, reference = "agrapa_adaptive"):
    '''mean stopping time per design and method, with paired comparisons against the reference method'''
    keys = ["family", "mu", "gap"]
    summary = results.groupby(keys + ["method"]).agg(mean_tau = ("tau", "mean"), median_tau = ("tau", "median"),
        se_tau = ("tau", lambda t: t.std(ddof = 1) / np.sqrt(len(t))), censored = ("censored", "mean"),
        reps = ("tau", "size")).reset_index()
    if reference in results["method"].unique():
        wide = results.pivot_table(index = keys + ["rep"], columns = "method", values = "tau")
        paired = []
        for method in wide.columns:
            diff = wide[method] - wide[reference]
            ratio = wide[method] / wide[reference]
            by_design = pd.DataFrame({"diff": diff, "ratio": ratio, "no_later": diff <= 0}).groupby(level = keys)
            paired.append(by_design.agg(mean_diff_vs_ref = ("diff", "mean"),
                se_diff_vs_ref = ("diff", lambda d: d.std(ddof = 1) / np.sqrt(len(d))),
                mean_ratio_vs_ref = ("ratio", "mean"), share_no_later_than_ref = ("no_later", "mean")
                ).reset_index().assign(method = method))
        summary = summary.merge(pd.concat(paired), on = keys + ["method"], how = "left")
    return summary


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type = int, default = 100, help = "replicates per design")
    parser.add_argument("--workers", type = int, default = max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type = int, default = 2026)
    parser.add_argument("--families", nargs = "+", default = ["beta", "bernoulli"], choices = ["beta", "bernoulli"])
    parser.add_argument("--mus", nargs = "+", type = float, default = [0.55, 0.6, 0.65, 0.7, 0.75], help = "global means")
    parser.add_argument("--gaps", nargs = "+", type = float, default = [0.0, 0.2, 0.4], help = "mu_2 - mu_1")
    parser.add_argument("--methods", nargs = "+", default = METHODS[0:3], choices = METHODS)
    parser.add_argument("--n-max", type = int, default = 2000, help = "maximum draws per stratum")
    parser.add_argument("--n-start", type = int, default = 64, help = "first prefix length per stratum")
    parser.add_argument("--n-bands", type = int, default = 200, help = "bands along C for adaptive AGRAPA")
    parser.add_argument("--alpha", type = float, default = 0.05)
    parser.add_argument("--c-max", type = float, default = 0.9, help = "cap on the betting fraction for every method")
    parser.add_argument("--n-burn", type = int, default = 2,
        help = "burn-in of waterfill_uits for S1/S2: reference null (eta_0, eta_0) until every stratum has this many draws")
    parser.add_argument("--out-dir", default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Results"))
    parser.add_argument("--prefix", default = "convexity_cost")
    args = parser.parse_args()

    designs = list(itertools.product(args.families, args.mus, args.gaps))
    for family, mu, gap in designs:
        assert 0 < mu - gap / 2 and mu + gap / 2 < 1, "stratum means must be in (0, 1)"
    settings = dict(seed = args.seed, n_max = args.n_max, n_start = args.n_start, n_bands = args.n_bands,
        alpha = args.alpha, c_max = args.c_max, methods = args.methods, n_burn = args.n_burn)
    tasks = [(d, family, mu, gap, rep, settings) for d, (family, mu, gap) in enumerate(designs) for rep in range(args.reps)]
    print(f"{len(designs)} designs x {args.reps} replicates x {len(args.methods)} methods on {args.workers} workers")
    start = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for i, chunk in enumerate(pool.imap_unordered(run_replicate, tasks, chunksize = 1)):
            rows.extend(chunk)
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                print(f"  {i + 1}/{len(tasks)} replicates, {time.time() - start:.0f} s")
    results = pd.DataFrame(rows).sort_values(["family", "mu", "gap", "rep", "method"]).reset_index(drop = True)
    summary = summarize(results)
    os.makedirs(args.out_dir, exist_ok = True)
    results.to_csv(os.path.join(args.out_dir, args.prefix + "_results.csv"), index = False)
    summary.to_csv(os.path.join(args.out_dir, args.prefix + "_summary.csv"), index = False)

    table = summary.pivot_table(index = ["family", "mu", "gap"], columns = "method", values = "mean_tau")
    if "agrapa_adaptive" in table.columns:
        for method in [m for m in ["s1_kelly_ref", "s2_taylor_ref"] if m in table.columns]:
            table[method + "/agrapa"] = table[method] / table["agrapa_adaptive"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        print("\nmean stopping time (draws):")
        print(table)
    print(f"\nwrote {args.prefix}_results.csv and {args.prefix}_summary.csv to {os.path.abspath(args.out_dir)}"
        f" ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
