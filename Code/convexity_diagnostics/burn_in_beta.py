'''
Choosing the burn-in of waterfill_uits (n_burn) on continuous data (see README.md in this folder).
For Bernoulli data, n_burn = 0, 1, 2 give identical S1 bets (followup_checks.py, part B), so this uses Beta strata,
Beta(4 mu_k, 4 (1 - mu_k)), K = 2, w = (1/2, 1/2), eta_0 = 1/2, round robin, and runs waterfill_uits(strategy = "kelly_ref")
itself, with the same data for every n_burn (paired comparisons).
Usage: python burn_in_beta.py [reps (default 150)] [workers (default 9)]; about 25 minutes on 9 cores.
Writes burn_in_beta.csv next to this script.
'''
import os, sys
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from utils import waterfill_uits, Allocations
warnings.filterwarnings("ignore", category = RuntimeWarning)

BURNS = [1, 2, 5, 10]
THR = np.log(20)
N_MAX = 1500
DESIGNS = [(0.45, 0.65), (0.55, 0.55), (0.5, 0.7), (0.35, 0.75)]


def stopping_time(x, n_burn):
    '''first t with log UI-TS >= THR, run on prefixes of 64, 128, ... draws per stratum (the bets are predictable)'''
    m = 64
    while True:
        path = waterfill_uits([x_k[:m] for x_k in x], np.array([1, 1]), Allocations.round_robin, strategy = "kelly_ref",
            running_max = "none", n_burn = n_burn)[0]
        hit = np.flatnonzero(path >= THR)
        if hit.size:
            return int(hit[0])
        if m >= len(x[0]):
            return 2 * len(x[0])
        m = min(2 * m, len(x[0]))


def task(args):
    mus, rep = args
    rng = np.random.default_rng([8, int(round(100 * mus[0])), int(round(100 * mus[1])), rep])
    x = [rng.beta(4 * m, 4 * (1 - m), N_MAX) for m in mus]
    return [dict(design = str(mus), rep = rep, n_burn = b, tau = stopping_time(x, b)) for b in BURNS]


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    with Pool(workers) as pool:
        rows = [r for ch in pool.imap_unordered(task, [(d, r) for d in DESIGNS for r in range(reps)], chunksize = 2) for r in ch]
    df = pd.DataFrame(rows).sort_values(["design", "n_burn", "rep"])
    df.to_csv(os.path.join(HERE, "burn_in_beta.csv"), index = False)
    w = df.pivot_table(index = ["design", "rep"], columns = "n_burn", values = "tau")
    out = {}
    for b in BURNS:
        out[f"mean tau, n_burn = {b}"] = w[b].groupby(level = 0).mean().round(1)
        if b != 2:
            out[f"{b} - 2"] = (w[b] - w[2]).groupby(level = 0).agg(lambda d: f"{d.mean():.1f} +/- {d.std() / np.sqrt(len(d)):.1f}")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(out))
