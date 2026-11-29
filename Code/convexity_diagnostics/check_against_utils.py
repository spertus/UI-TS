'''
Checks that the fast grid implementations in min_penalty_diagnostic.py agree with the functions in Code/utils.py
(see README.md in this folder). Takes about a minute.
  1. the closed-form Bernoulli Kelly fraction equals kelly_fraction (bisection)
  2. the vectorized GRAPA and AGRAPA log-terms equal those from Bets.kelly_reference (whose default, eta_ref = eta, is
     GRAPA with the fraction capped at c_max) and Bets.agrapa
  3. the grid S1 equals waterfill_uits(strategy = "kelly_ref", n_burn = 0) up to the grid resolution of the minimizer
  4. the grid AGRAPA UI-TS (exact bets at each grid point) is close to banded_uits with 200 bands (running_max = False)
'''
import os, sys
import warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import min_penalty_diagnostic as md
from utils import kelly_fraction, Bets, waterfill_uits, banded_uits, construct_eta_bands, Allocations
warnings.filterwarnings("ignore", category = RuntimeWarning)

def first_cross(path):
    hit = np.flatnonzero(path >= md.THR)
    return int(hit[0]) if hit.size else None

rng = np.random.default_rng(0)
errs = []
for _ in range(200):
    n = rng.integers(1, 40); x = (rng.random(n) < rng.uniform(0.2, 0.9)).astype(float); e = rng.uniform(0.05, 0.95)
    errs.append(abs(md.kelly_c(x.mean(), e) - kelly_fraction(x, e, md.C_MAX)))
print(f"1. closed-form Kelly fraction vs kelly_fraction: max |difference| = {max(errs):.1e}")

p = (0.45, 0.65); e1, _ = md.eta_star(*p); etas = np.array([0.3, e1, 0.55]); E = (etas, 1 - etas)
x = [(rng.random(300) < p[k]).astype(float) for k in range(2)]
for method, bet in [("grapa", lambda x_, e_: Bets.kelly_reference(x_, e_, c_max = md.C_MAX)),
                    ("agrapa", lambda x_, e_: Bets.agrapa(x_, e_, c = md.C_MAX))]:
    T = md.vector_method(method, x, p, (e1, 1 - e1), E)
    err = max(np.max(np.abs(T[k][g] - np.log1p(bet(x[k], E[k][g]) * (x[k] - E[k][g])))) for k in range(2) for g in range(3))
    print(f"2. {method}: max |difference| in the log-terms = {err:.1e}")

bands = construct_eta_bands(md.ETA_0, np.array([0.5, 0.5]), n_bands = 200)
for design, p in md.DESIGNS.items():
    s1_diff, s1_tau, ag_diff, ag_tau = [], [], [], []
    for rep in range(10):
        x, E, i_star, e_star = md.setup(p, rep, n = 800) #the first 800 draws per stratum of the diagnostic's data
        s1_grid = md.s1_sequential(x, E, i_star)[0]
        s1_wf = waterfill_uits(x, np.array([1, 1]), Allocations.round_robin, strategy = "kelly_ref", running_max = "none",
            n_burn = 0)[0]
        s1_diff.append(np.max(np.abs(s1_grid - s1_wf))); s1_tau.append((first_cross(s1_grid), first_cross(s1_wf)))
        if rep < 3:
            ag_grid = md.paths_from_terms(*md.vector_method("agrapa", x, p, e_star, E), i_star)[0]
            ag_band = banded_uits(x, np.array([1, 1]), bands, lambda x_, e_: Bets.agrapa(x_, e_, c = md.C_MAX),
                allocation_func = Allocations.round_robin, running_max = False)[0]
            ag_diff.append(np.max(np.abs(ag_grid - ag_band))); ag_tau.append((first_cross(ag_grid), first_cross(ag_band)))
    print(f"3. {design}, 10 reps: S1 grid vs waterfill_uits: max |difference| = {max(s1_diff):.3f};"
        f" stopping times (grid, waterfill) {s1_tau}")
    print(f"4. {design}, 3 reps: AGRAPA grid vs banded_uits: max |difference| = {max(ag_diff):.3f};"
        f" stopping times (grid, banded) {ag_tau}")
