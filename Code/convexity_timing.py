'''
Compute time of the water-filling UI-TS (S1, waterfill_uits) and of AGRAPA bet separately at every intersection null
(banded_uits), as functions of the number of strata K and the number of draws per stratum N.

Each run computes the whole UI-TS path, min_eta M_t(eta) for t = 1, ..., K N, with round-robin selection, equal
stratum weights, eta_0 = 1/2, and Beta(2.4, 1.6) data (mean 0.6) in every stratum. Times are wall-clock seconds for
one run on one core, run one after another.

Water-filling: S1 (strategy = "kelly_ref"), for every K and N in the grid.
Banded AGRAPA: the minimum over C is taken over the vertices of a grid of cells covering C, with the AGRAPA bets in
each cell set at the componentwise maximum of its vertices (as in convexity_cost_simulation.py).
    K = 2: 200 bands (spacing 0.005 in eta_1), the grid used in convexity_cost_simulation.py.
    K = 3: a triangulation of C (a hexagon) with spacing h, which has 1.5 / h^2 triangles. At the spacing used for
           K = 2 (0.005) that is 60,000 triangles, too many to run here, so the runs use h = 0.05 (600 triangles)
           and, for N = 100, h = 0.025 (2,400 triangles, to check that the time is proportional to the number of
           cells). The time at h = 0.005 is extrapolated.
    K > 3: not run. Covering C at spacing h takes about P_K (K - 1)! / h^(K - 1) simplices, where P_K is the
           (K - 1)-dimensional volume of C projected onto its first K - 1 coordinates. The time is extrapolated.
Extrapolations assume that time = a * (number of cells) * K * (K N): each cell computes K bet sequences of length N
and evaluates the I-TSM, over K N draws, at its K vertices. The constant a is fitted to the measured banded runs.

Usage (from Code/, about 10 minutes):
    python convexity_timing.py
Writes ../Results/convexity_timing_results.csv and prints the table (saved in ../Results/convexity_timing_output.txt).
'''
import os, time, math, warnings
import numpy as np
import pandas as pd
from utils import waterfill_uits, banded_uits, construct_eta_bands, Allocations, Bets
warnings.filterwarnings("ignore", category = RuntimeWarning)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Results")
ETA_0, C_MAX, SPACING = 0.5, 0.9, 0.005
K_GRID, N_GRID = [2, 3, 5, 10, 25], [100, 300, 1000]
BANDED_RUNS = [(2, n, 200) for n in N_GRID] + [(3, n, 20) for n in N_GRID] + [(3, 100, 40)] #(K, N, cells per axis)

def data(K, N, seed = 0):
    rng = np.random.default_rng([seed, K, N])
    return [rng.beta(4 * 0.6, 4 * 0.4, N) for _ in range(K)]

def triangle_bands(m, eta_0 = ETA_0):
    '''
    triangulate C = {eta in [0,1]^3 : eta_1 + eta_2 + eta_3 = 3 eta_0} (equal weights) with spacing h = 1 / m:
    split each grid square in (eta_1, eta_2) along its anti-diagonal and keep the triangles inside C. The edges of C
    are the lines eta_1 + eta_2 = 3 eta_0 - 1 and 3 eta_0, which are grid anti-diagonals when (3 eta_0 - 1) m is an
    integer, so the triangles cover C exactly. Returns bands in the format of construct_eta_bands
    '''
    lo, hi = round((3 * eta_0 - 1) * m), round(3 * eta_0 * m)
    assert abs(lo - (3 * eta_0 - 1) * m) < 1e-9, "(3 eta_0 - 1) m must be an integer"
    bands = []
    for i in range(m):
        for j in range(m):
            for tri in [((i, j), (i + 1, j), (i, j + 1)), ((i + 1, j), (i, j + 1), (i + 1, j + 1))]:
                sums = [a + b for a, b in tri]
                if lo <= min(sums) and max(sums) <= hi:
                    vertices = tuple(np.array([a / m, b / m, 3 * eta_0 - (a + b) / m]) for a, b in tri)
                    bands.append([vertices, np.mean(vertices, 0)])
    return bands

def n_cells(K, h = SPACING, eta_0 = ETA_0):
    '''number of simplices of side h needed to cover C (equal weights), P_K (K - 1)! / h^(K - 1)'''
    if K == 2:
        return round(1 / h)
    d = K - 1
    irwin_hall = lambda x: sum((-1) ** k * math.comb(d, k) * (x - k) ** d for k in range(int(math.floor(x)) + 1)) / math.factorial(d)
    P = irwin_hall(K * eta_0) - irwin_hall(K * eta_0 - 1) #P(U_1 + ... + U_{K-1} in [K eta_0 - 1, K eta_0])
    return P * math.factorial(d) / h ** d

def timed(f):
    start = time.perf_counter(); f(); return time.perf_counter() - start

def main():
    rows = []
    for K in K_GRID:
        for N in N_GRID:
            x = data(K, N)
            sec = timed(lambda: waterfill_uits(x, np.ones(K), Allocations.round_robin, strategy = "kelly_ref",
                eta_0 = ETA_0, c_max = C_MAX, running_max = "none"))
            rows.append(dict(method = "waterfill_s1", K = K, N = N, cells = np.nan, spacing = np.nan, seconds = sec,
                measured = True))
            print(f"water-filling  K = {K:2d}  N = {N:4d}  {sec:7.1f} s", flush = True)
    agrapa = lambda x_, e_: Bets.agrapa(x_, e_, c = C_MAX)
    for K, N, m in BANDED_RUNS:
        bands = construct_eta_bands(ETA_0, np.ones(2), n_bands = m) if K == 2 else triangle_bands(m)
        if K == 3:
            assert len(bands) == round(n_cells(3, 1 / m))
        x = data(K, N)
        sec = timed(lambda: banded_uits(x, np.ones(K), bands, agrapa, allocation_func = Allocations.round_robin,
            running_max = False))
        rows.append(dict(method = "banded_agrapa", K = K, N = N, cells = len(bands), spacing = 1 / m, seconds = sec,
            measured = True))
        print(f"banded AGRAPA  K = {K:2d}  N = {N:4d}  {len(bands):5d} cells  {sec:7.1f} s", flush = True)
    results = pd.DataFrame(rows)
    banded = results[results.method == "banded_agrapa"]
    a_by_run = banded.seconds / (banded.cells * banded.K * banded.K * banded.N)
    a = float(np.median(a_by_run))
    print(f"\nseconds / (cells * K * K N) over the banded runs: {a_by_run.min():.2e} to {a_by_run.max():.2e};"
        f" extrapolations use the median, {a:.2e}")
    for K in K_GRID:
        cells = n_cells(K)
        for N in N_GRID if K > 2 else []: #K = 2 is measured at the same spacing
                rows.append(dict(method = "banded_agrapa", K = K, N = N, cells = cells, spacing = SPACING,
                    seconds = a * cells * K * K * N, measured = False))
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(RESULTS, "convexity_timing_results.csv"), index = False)

    def fmt(sec):
        if sec < 600:
            return f"{sec:.1f} s"
        for unit, size in [("hours", 3600), ("days", 86400), ("years", 3.156e7)]:
            value = sec / size
            if value < 100 or unit == "years":
                break
        return f"~{value:.2g} {unit}" if value < 1e4 else f"~{value:.0e} {unit}"
    print("\nWhole UI-TS path over K N draws (s = measured; ~ = extrapolated)\n")
    print("| K | method | cells | " + " | ".join(f"N = {N}" for N in N_GRID) + " |")
    print("|---|---|---|" + "---|" * len(N_GRID))
    for K in K_GRID:
        r = results[(results.K == K) & (results.method == "waterfill_s1")].set_index("N")
        print(f"| {K} | water-filling (S1) | | " + " | ".join(fmt(r.seconds[N]) for N in N_GRID) + " |")
        b = results[(results.K == K) & (results.method == "banded_agrapa")]
        for (cells, measured), g in b.groupby(["cells", "measured"], sort = False):
            g = g.set_index("N")
            spacing = g.spacing.iloc[0]
            label = f"{cells:,.0f} (h = {spacing:g})" if cells < 1e6 else f"{cells:.0e} (h = {spacing:g})"
            print(f"| | banded AGRAPA | {label} | " + " | ".join(fmt(g.seconds[N]) if N in g.index else "" for N in N_GRID) + " |")

if __name__ == "__main__":
    main()
