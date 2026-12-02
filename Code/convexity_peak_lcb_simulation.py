'''
Stopping times of the convexifying UI-TSs (S1 and S2, minimized over C by water-filling) against PEAK (Cho, Gan, and
Kallus 2024) and the LCB method (Sidak-combined lower confidence bounds), as the number of strata K grows.

Populations: K strata of equal size (weights w_k = 1/K), Beta(4 mu_k, 4 (1 - mu_k)) as in experiment F of the convexity
note. With no gap every stratum has mean mu; with a gap the strata are polarized into two halves with means
mu - gap/2 and mu + gap/2 (so K must be even). The global null is eta_0 = 1/2 and alpha = 0.05. Draws are with
replacement and every method selects strata by round robin. Each replicate draws one dataset, which every method uses
(common random numbers), so the differences are paired. The outcome is the number of draws until the test rejects.

Methods (choose with --methods):
    s1_kelly_ref    S1: the null-free Kelly fraction at the lagged minimizer, waterfill_uits(strategy = "kelly_ref")
    s2_taylor_ref   S2: the AGRAPA (Taylor) fraction at the lagged minimizer, waterfill_uits(strategy = "taylor_ref")
                    Both stop at the first t with min_{eta in C} M_t(eta) >= 1/alpha, use the burn-in n_burn = 2, and
                    cap the fraction at c_max.
    peak            PEAK: the bets of Bets.peak (c = 0.26, lagged mean seeded with mu_0 = 1/2) in each stratum, and the
                    average of the K capital processes, E_t(m) = (1/K) sum_k K_t^k(m_k). It rejects at the first t
                    with min_m E_t(m) >= 1/alpha, the minimum taken over the composite null {m : w . m <= eta_0},
                    computed exactly by peak_min (any K; peak_uits is limited to K = 2 and only searches a grid).
                    E_t(m) at any fixed m in the null bounds the minimum from above and is cheap to compute for every t
                    at once, so peak_min is only called at the times where that bound reaches 1/alpha (starting from
                    m = (eta_0, ..., eta_0) and moving to each new minimizer); the stopping time is exact.
    lcb             LCB: a betting lower confidence bound in each stratum (AGRAPA bets with c = c_max, at the Sidak
                    level 1 - (1 - alpha)^(1/K), on a grid of nulls with resolution 1/--lcb-breaks), combined as
                    sum_k w_k LCB_k; it rejects at the first t with combined bound > eta_0. The bound is the same as
                    global_lower_bound's (checked to be identical), but computed for the whole grid of nulls at once.

Each replicate draws n_max = ceil(--total-max / K) values per stratum, so every K has (about) the same budget of total
draws. A method that has not rejected within that budget is recorded at K n_max draws, with censored = True.

Usage (from Code/):
    python convexity_peak_lcb_simulation.py                                 # full run, about 70 minutes on 9 cores
    python convexity_peak_lcb_simulation.py --mus 0.5 --Ks 2 10 100 --total-max 2000 --prefix convexity_peak_lcb_null
                                                                            # type I error check (null true)
    python convexity_peak_lcb_simulation.py --reps 2 --Ks 2 10 --mus 0.6    # quick check
Writes <prefix>_results.csv (one row per design, replicate, and method) and <prefix>_summary.csv to --out-dir.
'''
import os
#one numpy thread per worker process: the arrays are small, and the workers already use all the cores
for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_var, "1")
import argparse
import itertools
import math
import time
import warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from utils import Bets, Allocations, waterfill_uits, selector, PeakObjective, peak_min, _pad

warnings.filterwarnings("ignore", category = RuntimeWarning)

METHODS = ["s1_kelly_ref", "s2_taylor_ref", "peak", "lcb"]
BETA_CONCENTRATION = 4
ETA_0 = 0.5
PEAK_C, PEAK_MU_0 = 0.26, 0.5


def stratum_means(K, mu, gap):
    '''no gap: every stratum at mu; with a gap, the first K/2 strata at mu - gap/2 and the rest at mu + gap/2'''
    if gap == 0:
        return np.full(K, mu)
    assert K % 2 == 0, "a gap needs an even number of strata"
    return np.repeat([mu - gap / 2, mu + gap / 2], K // 2)


def uits_stopping_time(strategy, x, threshold, c_max, n_burn, n_start):
    '''first t with min_eta log M_t(eta) >= threshold for waterfill_uits, using prefixes of n_start, 2 n_start, ...
    draws per stratum (the bets and round-robin selections are predictable, so this equals running all the data)'''
    K, n_max = len(x), len(x[0])
    m = min(n_start, n_max)
    while True:
        path = waterfill_uits([x_k[0:m] for x_k in x], np.ones(K), Allocations.round_robin, strategy = strategy,
            eta_0 = ETA_0, c_max = c_max, running_max = "none", n_burn = n_burn)[0]
        crossed = np.flatnonzero(path >= threshold)
        if crossed.size > 0:
            return int(crossed[0])
        if m == n_max:
            return None
        m = min(2 * m, n_max)


def peak_stopping_time(x, T_k, threshold):
    '''first t with log min_{w . m <= eta_0} E_t(m) >= threshold for PEAK with round robin (None if it never does)'''
    K = len(x)
    w = np.ones(K) / K
    X, mask = _pad(x)
    MU, _ = _pad([(PEAK_MU_0 + np.concatenate(([0.0], np.cumsum(x_k)[:-1]))) / np.arange(1, len(x_k) + 1) for x_k in x])
    rows = np.arange(K)
    def log_E_path(m):
        #log E_t(m) for every t: cumulative log capital of each stratum, read off at its draw count at time t
        q = np.where(mask, 1 + (MU - m[:, None]) * (X - m[:, None]) / PEAK_C, 1.0)
        L = np.concatenate((np.zeros((K, 1)), np.cumsum(np.log(q), axis = 1)), axis = 1)
        return logsumexp(L[rows, T_k], axis = 1) - np.log(K)
    m, t_start = np.full(K, ETA_0), 1
    while True:
        hit = np.flatnonzero(log_E_path(m)[t_start:] >= threshold)
        if hit.size == 0:
            return None
        t = t_start + int(hit[0])
        value, m = peak_min(PeakObjective([x[k][0:T_k[t, k]] for k in range(K)], c = PEAK_C, mu_0 = PEAK_MU_0), w, ETA_0)
        if value >= threshold:
            return t
        t_start = t + 1


def stratum_lcb(x, alpha_k, c_max, breaks, block_size = 2_000_000):
    '''
    lower_confidence_bound(x, AGRAPA with c = c_max, alpha_k, breaks = breaks), with the same output, computed for the
    whole grid of nulls at once (Bets.agrapa broadcasts over a column of nulls) instead of one mart call per grid point;
    the grid is processed in blocks of about block_size entries to bound memory
    '''
    grid = np.arange(0, 1 + 1 / breaks, step = 1 / breaks)
    n = len(x)
    threshold = np.log(1 / alpha_k)
    lb = np.full(n + 1, np.nan)
    for block in np.array_split(np.arange(len(grid)), max(1, len(grid) * (n + 1) // block_size)):
        eta = grid[block][:, None]
        lam = Bets.agrapa(x, eta, c = c_max)
        with np.errstate(invalid = "ignore"):
            terms = 1 + lam * (x[None, :] - eta)
        terms = np.where(np.isnan(terms), 1.0, terms) #as in mart
        log_mart = np.log(np.concatenate((np.ones((len(block), 1)), np.cumprod(terms, axis = 1)), axis = 1))
        inside = log_mart < threshold #grid nulls in the confidence set, after each number of draws
        new = inside.any(axis = 0) & np.isnan(lb)
        lb[new] = grid[block][np.argmax(inside, axis = 0)[new]]
    lb[np.isnan(lb)] = grid[0] #lower_confidence_bound returns grid[argmax(all False)] = grid[0]
    return lb


def lcb_stopping_time(x, T_k, alpha, c_max, breaks):
    '''first t with the Sidak-combined lower confidence bound > eta_0 (None if it never is); the same bound as
    global_lower_bound(x, N, AGRAPA, Allocations.round_robin, alpha, breaks = breaks) with equal stratum sizes'''
    K = len(x)
    w = np.ones(K) / K
    alpha_k = 1 - (1 - alpha) ** (1 / K) #Sidak, as in global_lower_bound
    lcbs = [stratum_lcb(x_k, alpha_k, c_max, breaks) for x_k in x]
    running_lcbs = np.stack([lcbs[k][T_k[:, k]] for k in range(K)], axis = 1)
    crossed = np.flatnonzero(np.matmul(running_lcbs, w) > ETA_0)
    return int(crossed[0]) if crossed.size > 0 else None


def run_replicate(task):
    design_id, K, mu, gap, rep, args = task
    rng = np.random.default_rng([args["seed"], design_id, rep])
    mus = stratum_means(K, mu, gap)
    n_max = math.ceil(args["total_max"] / K)
    x = [rng.beta(BETA_CONCENTRATION * mu_k, BETA_CONCENTRATION * (1 - mu_k), n_max) for mu_k in mus]
    threshold = np.log(1 / args["alpha"])
    rows = []
    for method in args["methods"]:
        start = time.perf_counter()
        if method in ["s1_kelly_ref", "s2_taylor_ref"]:
            strategy = "kelly_ref" if method == "s1_kelly_ref" else "taylor_ref"
            n_start = max(4, math.ceil(args["total_start"] / K))
            tau = uits_stopping_time(strategy, x, threshold, args["c_max"], args["n_burn"], n_start)
        elif method == "peak":
            T_k = selector(x, np.ones(K), Allocations.round_robin, eta = None, lam = None)
            tau = peak_stopping_time(x, T_k, threshold)
        else:
            T_k = selector(x, np.ones(K), Allocations.round_robin, eta = None, lam = None)
            tau = lcb_stopping_time(x, T_k, args["alpha"], args["c_max"], args["lcb_breaks"])
        rows.append(dict(K = K, mu = mu, gap = gap, rep = rep, method = method,
            tau = tau if tau is not None else K * n_max, censored = tau is None, max_draws = K * n_max,
            seconds = time.perf_counter() - start))
    return rows


def summarize(results, reference = "s1_kelly_ref"):
    '''mean stopping time per design and method, with paired comparisons against the reference method'''
    keys = ["K", "mu", "gap"]
    summary = results.groupby(keys + ["method"]).agg(mean_tau = ("tau", "mean"), median_tau = ("tau", "median"),
        se_tau = ("tau", lambda t: t.std(ddof = 1) / np.sqrt(len(t))), censored = ("censored", "mean"),
        max_draws = ("max_draws", "first"), mean_seconds = ("seconds", "mean"), reps = ("tau", "size")).reset_index()
    if reference in results["method"].unique():
        wide = results.pivot_table(index = keys + ["rep"], columns = "method", values = "tau")
        paired = []
        for method in wide.columns:
            diff = wide[method] - wide[reference]
            by_design = pd.DataFrame({"diff": diff, "ratio": wide[method] / wide[reference]}).groupby(level = keys)
            paired.append(by_design.agg(mean_diff_vs_ref = ("diff", "mean"),
                se_diff_vs_ref = ("diff", lambda d: d.std(ddof = 1) / np.sqrt(len(d))),
                mean_ratio_vs_ref = ("ratio", "mean")).reset_index().assign(method = method))
        summary = summary.merge(pd.concat(paired), on = keys + ["method"], how = "left")
    return summary


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type = int, default = 100, help = "replicates per design")
    parser.add_argument("--workers", type = int, default = max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type = int, default = 2027)
    parser.add_argument("--Ks", nargs = "+", type = int, default = [2, 4, 6, 10, 100], help = "numbers of strata")
    parser.add_argument("--mus", nargs = "+", type = float, default = [0.55, 0.6, 0.65, 0.7], help = "global means")
    parser.add_argument("--gaps", nargs = "+", type = float, default = [0.0, 0.5],
        help = "difference between the means of the two halves of the strata")
    parser.add_argument("--methods", nargs = "+", default = METHODS, choices = METHODS)
    parser.add_argument("--total-max", type = int, default = 20000, help = "budget of total draws (all strata)")
    parser.add_argument("--total-start", type = int, default = 128, help = "first prefix length (total) for S1/S2")
    parser.add_argument("--alpha", type = float, default = 0.05)
    parser.add_argument("--c-max", type = float, default = 0.9, help = "cap on the betting fraction for S1, S2, LCB")
    parser.add_argument("--n-burn", type = int, default = 2, help = "burn-in of waterfill_uits for S1/S2")
    parser.add_argument("--lcb-breaks", type = int, default = 1000, help = "grid resolution of each stratum's LCB")
    parser.add_argument("--out-dir", default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Results"))
    parser.add_argument("--prefix", default = "convexity_peak_lcb")
    args = parser.parse_args()

    designs = list(itertools.product(args.Ks, args.mus, args.gaps))
    for K, mu, gap in designs:
        mus = stratum_means(K, mu, gap)
        assert np.all((0 < mus) & (mus < 1)), "stratum means must be in (0, 1)"
    settings = dict(seed = args.seed, total_max = args.total_max, total_start = args.total_start, alpha = args.alpha,
        c_max = args.c_max, methods = args.methods, n_burn = args.n_burn, lcb_breaks = args.lcb_breaks)
    #largest K first, so the slowest replicates do not finish last
    tasks = [(d, K, mu, gap, rep, settings) for d, (K, mu, gap) in enumerate(designs) for rep in range(args.reps)]
    tasks.sort(key = lambda task: -task[1])
    print(f"{len(designs)} designs x {args.reps} replicates x {len(args.methods)} methods on {args.workers} workers",
        flush = True)
    start = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for i, chunk in enumerate(pool.imap_unordered(run_replicate, tasks, chunksize = 1)):
            rows.extend(chunk)
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                print(f"  {i + 1}/{len(tasks)} replicates, {time.time() - start:.0f} s", flush = True)
    results = pd.DataFrame(rows).sort_values(["K", "mu", "gap", "rep", "method"]).reset_index(drop = True)
    summary = summarize(results)
    os.makedirs(args.out_dir, exist_ok = True)
    results.to_csv(os.path.join(args.out_dir, args.prefix + "_results.csv"), index = False)
    summary.to_csv(os.path.join(args.out_dir, args.prefix + "_summary.csv"), index = False)

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 500):
        print("\nmean stopping time (draws), with the share of replicates censored in parentheses:")
        cell = summary.assign(cell = summary.mean_tau.round(0).astype(int).astype(str) + " ("
            + (100 * summary.censored).round(0).astype(int).astype(str) + "%)")
        print(cell.pivot_table(index = ["gap", "mu", "K"], columns = "method", values = "cell", aggfunc = "first"))
        print("\nmean seconds per replicate:")
        print(summary.pivot_table(index = "K", columns = "method", values = "mean_seconds").round(2))
    print(f"\nwrote {args.prefix}_results.csv and {args.prefix}_summary.csv to {os.path.abspath(args.out_dir)}"
        f" ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
