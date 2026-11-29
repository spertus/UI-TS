'''
Follow-up checks for min_penalty_diagnostic.py (see README.md in this folder). Same Bernoulli data as that script.
  A. fraction accuracy: S1's fraction c(p_hat_k, eta_hat_k) at the lagged minimizer vs the predictable Kelly fraction
     at the true null, c(p_hat_k, eta*_k) (GRAPA's fraction at eta*), both against the oracle fraction c*_k (K = 2)
  B. S1 with a burn-in: reference null (eta_0, eta_0) until every stratum has n_burn draws, then the lagged minimizer
  C. K = 3: the oracle price of the minimum for Kelly everywhere should be about (K - 1)/2 = 1 nat, and should stay
     small for the null-free fraction at eta*
Usage: python followup_checks.py [reps (default 300)] [workers (default 9)]; about 1 minute on 9 cores.
Writes followup_k2.csv and followup_k3.csv next to this script.
'''
import os, sys
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")
from multiprocessing import Pool
import numpy as np
import pandas as pd
import min_penalty_diagnostic as md

HERE = os.path.dirname(os.path.abspath(__file__))
BURNS = [0, 2, 5, 10, 25]
M3 = 200 #K = 3 lattice: coordinates on the grid (1, ..., M3) / M3


def task_k2(args):
    name, p, rep = args
    x, E, i_star, e_star = md.setup(p, rep)
    c_star = [float(md.kelly_c(p[k], e_star[k])) for k in range(2)]
    rows = []
    for n_burn in BURNS:
        pmin, _, fractions = md.s1_sequential(x, E, i_star, n_burn = n_burn)
        hit = np.flatnonzero(pmin >= md.THR)
        row = dict(design = name, rep = rep, n_burn = n_burn, tau = int(hit[0]) if hit.size else 2 * md.N_PER)
        if n_burn == 0:
            #squared errors of the fractions for draws j = 2, 3, ... in each stratum (draw 1 always bets 0)
            j = np.array([f[1] for f in fractions]); k = np.array([f[0] for f in fractions])
            c_s1 = np.array([f[2] for f in fractions])
            c_grapa = np.array([0.0 if jj == 0 else float(md.kelly_c(x[kk][:jj].mean(), e_star[kk])) for kk, jj in zip(k, j)])
            cs = np.array(c_star)[k]
            for lo, hi in [(1, 50), (50, 500), (500, 2000)]:
                sel = (j >= lo) & (j < hi)
                row[f"mse_s1_{lo}-{hi}"] = np.mean((c_s1[sel] - cs[sel]) ** 2)
                row[f"mse_grapa_{lo}-{hi}"] = np.mean((c_grapa[sel] - cs[sel]) ** 2)
        rows.append(row)
    return rows


def lattice3(eta_0 = 0.5):
    '''indices into the grid g of the points of C (K = 3, w = 1/3) whose coordinates are on the grid'''
    S = int(round(3 * eta_0 * M3)); I, J = np.meshgrid(np.arange(1, M3 + 1), np.arange(1, M3 + 1), indexing = "ij")
    L = S - I - J; ok = (L >= 1) & (L <= M3)
    return [I[ok] - 1, J[ok] - 1, L[ok] - 1]


def task_k3(args):
    p, rep, e_star = args
    g = np.arange(1, M3 + 1) / M3; idx = lattice3()
    i_star = int(np.flatnonzero((np.abs(g[idx[0]] - e_star[0]) < 1e-9) & (np.abs(g[idx[1]] - e_star[1]) < 1e-9))[0])
    n = 2000; rng = np.random.default_rng([77, rep] + [int(round(1000 * q)) for q in p])
    x = [(rng.random(n) < p[k]).astype(float) for k in range(3)]
    rows = []
    for method in ["oracle_kelly", "oracle_nullfree"]:
        Ls = []
        for k in range(3):
            c = md.kelly_c(p[k], g)[:, None] if method == "oracle_kelly" else md.kelly_c(p[k], e_star[k])
            T = np.log(1 - c + c * x[k][None, :] / g[:, None])
            Ls.append(np.concatenate([np.zeros((M3, 1)), np.cumsum(T, 1)], 1))
        row = dict(design = str(p), rep = rep, method = method)
        for t in [300, 1500, 3000, 6000]:
            nk = [(t + 2 - k) // 3 for k in range(3)] #round robin from stratum 0
            obj = sum(Ls[k][idx[k], nk[k]] for k in range(3))
            row[f"pen_{t}"] = obj[i_star] - obj.min()
        rows.append(row)
    return rows


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    with Pool(workers) as pool:
        rows = [r for ch in pool.imap_unordered(task_k2, [(name, p, r) for name, p in md.DESIGNS.items() for r in range(reps)],
            chunksize = 4) for r in ch]
    df = pd.DataFrame(rows).sort_values(["design", "n_burn", "rep"])
    df.to_csv(os.path.join(HERE, "followup_k2.csv"), index = False)
    print("A. mean squared error of the fraction (vs the oracle c*), by draw number j in the stratum:")
    print("   S1 at the lagged minimizer vs the predictable Kelly fraction at the true eta*")
    print(df[df.n_burn == 0].groupby("design")[[c for c in df.columns if c.startswith("mse")]].mean().round(5))
    print("\nB. S1 mean stopping time by burn-in (reference (eta_0, eta_0) until every stratum has n_burn draws)")
    print(df.pivot_table(index = "design", columns = "n_burn", values = "tau", aggfunc = "mean").round(1))
    w = df.pivot_table(index = ["design", "rep"], columns = "n_burn", values = "tau")
    diffs = pd.DataFrame({f"{b} - 0": (w[b] - w[0]).groupby(level = 0).agg(lambda d: f"{d.mean():.1f} +/- {d.std() / np.sqrt(len(d)):.1f}")
        for b in BURNS[1:]})
    print("   paired differences from n_burn = 0 (mean +/- SE):"); print(diffs)

    g = np.arange(1, M3 + 1) / M3; idx = lattice3()
    tasks = []
    for p in [(0.55, 0.55, 0.55), (0.45, 0.55, 0.65)]:
        rate = np.mean([md.kappa(p[k], g[idx[k]]) for k in range(3)], 0); i = int(np.argmin(rate))
        e_star = tuple(float(g[idx[k][i]]) for k in range(3))
        print(f"\nK = 3 design {p}: eta* = {e_star}, gamma* = {rate[i]:.5f}")
        tasks += [(p, r, e_star) for r in range(200)]
    with Pool(workers) as pool:
        rows3 = [r for ch in pool.imap_unordered(task_k3, tasks, chunksize = 4) for r in ch]
    d3 = pd.DataFrame(rows3).sort_values(["design", "method", "rep"])
    d3.to_csv(os.path.join(HERE, "followup_k3.csv"), index = False)
    print("\nC. K = 3 oracle price of the minimum, log M_t(eta*) - min_C log M_t (nats);"
        " Wilks prediction for Kelly everywhere: (K - 1)/2 = 1")
    print(d3.groupby(["design", "method"])[[c for c in d3.columns if c.startswith("pen")]].mean().round(3))
