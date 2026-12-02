# Union-of-intersections test sequences (UI-TSs)

Code for [Spertus, Sridhar, and Stark (2026+)](https://arxiv.org/abs/2409.06680).
Contains tools to run hypothesis tests about means of bounded, stratified populations with sequential, finite-sample, nonparametric (SFSNP) level control. 
The primary tools are union-of-intersections test sequences (UI-TSs) and sequentially valid lower confidence bounds (LCBs).

The `Code` directory contains the following python scripts:

- `utils.py` contains all functions implementing the proposed methods
- `tests.py` contains unit tests for all functions (run `python -m pytest tests.py` from `Code/`)
- `significance_simulations.py` runs the t-test simulation that generated Figure 1
- `pointmass_simulations.py` runs the pointmass simulations presented in Section 7.1
- `bernoulli_simulations.py` runs the Bernoulli simulations presented in Section 7.2
- `gaussian_simulations.py` runs Gaussian simulations (not currently described in the manuscript)
- `pgd_time.py` times the convex UI-TS against the LCB method, as described in Section C.4
- `uits_convexity.py`, the `convexity_*.py` scripts and `convexity_diagnostics/` are for the convexity note; see
  [below](#convexity-note)
- `r_plots.R` contains the R code used to generate all plots in the paper

The `Results` directory contains CSV files with the simulation results. The convexity note's results are the
`convexity_*` files, and the figures and tables that its manuscript includes are in `Results/convexity_figures/` and
`Results/convexity_tables/`

## Code and results for the AoAS submission (`AoAS_submission/`)

`AoAS_submission/` is a frozen copy of the code, results and figures behind the paper as submitted to the
*Annals of Applied Statistics* ([arXiv:2409.06680v5](https://arxiv.org/abs/2409.06680v5)). It was copied, byte for
byte, from the tag `aoas-submission` (commit `3d69fce`).

- **Do not edit it.** `Code/tests.py::test_aoas_submission_manifest` checks every file against
  `AoAS_submission/MANIFEST.sha256`.
- `AoAS_submission/README.md` maps each figure and table of the submitted paper to the script and CSV that produced
  it, and explains how to rerun the scripts. The scripts import the sealed `AoAS_submission/Code/utils.py`, not
  `Code/utils.py`. Copy the directory elsewhere before rerunning anything, because the scripts write their output to
  the current directory.
- `Code/` keeps developing and may diverge from the sealed copy. For example, `Bets.universal_portfolio` in
  `Code/utils.py` is now predictable (the bet on observation i uses only observations 1, ..., i-1). The sealed copy
  keeps the earlier version, which none of the AoAS scripts use.

## Convexity note

Code and results for the draft note *Efficient convexifying bets and selections for union-of-intersections test
sequences*. The note is about betting rules of the form lambda_k(eta_k) = c_k / eta_k, where the fraction c_k does not
depend on the null. These make the UI-TS objective convex in the intersection null, so it can be minimised exactly and
quickly for any number of strata.

The manuscript is on Overleaf, not in this repository. The scripts write the figures and tables it includes to
`Results/convexity_figures/` and `Results/convexity_tables/`, under the file names that the manuscript uses, so they
can be uploaded as they are. (Until December 2026 the note lived in `Convexity/`, with its own `code/`, `manuscript/`
and `results/`; see the git history.)

### Scripts (in `Code/`)

| Script | What it does | Output |
|---|---|---|
| `convexity_simulations.py` | the note's experiments B, E, F, G, H and I (below) | `Results/convexity_exp_*.csv`; `tab_uits_K3.tex`, `tab_timing.tex`, `tab_selection.tex` and `numbers.tex` (macros for the numbers quoted in the text) in `Results/convexity_tables/` |
| `convexity_figures.py` | the note's figures, from those CSVs | `fig_kelly_known.pdf`, `fig_k2_anatomy.pdf`, `fig_stopping_beta.pdf`, `fig_two_point.pdf` in `Results/convexity_figures/` |
| `uits_convexity.py` | the engine of the two scripts above: betting rules vectorised over a grid of nulls (fixed, AGRAPA, GRAPA, binary Kelly, ST-Bern/ALPHA, negative exponential), the UP mixture by Gauss-Legendre quadrature, a lattice on C for K = 2, 3 (`Lattice`), a sequential UI-TS (`run_uits`) with round-robin, greedy and oracle selection, and convex envelopes | |
| `convexity_peak_lcb_simulation.py` | S1 and S2 against PEAK (Cho, Gan, and Kallus 2024) and the LCB method on Beta strata, for K = 2 to 100, with no gap or a gap of 0.5 between two halves of the strata; `--prefix convexity_peak_lcb_null` with `--mus 0.5` is the type I error check | `Results/convexity_peak_lcb_*.csv` |
| `convexity_peak_lcb_plot.py`, `convexity_peak_lcb_table.py` | plot those results, and write them as the LaTeX table `tab:peak_lcb` | `Results/convexity_peak_lcb_stopping_times{,_by_K}.{pdf,png}`, `Results/convexity_peak_lcb_table.tex` |
| `convexity_cost_simulation.py`, `convexity_cost_plot.py` | S1 and S2 against AGRAPA bet separately at every intersection null (via `banded_uits`), with round robin | `Results/convexity_cost_*` |
| `convexity_timing.py` | times the water-filling UI-TS (S1) and banded AGRAPA as functions of K and the draws per stratum | `Results/convexity_timing_*` |
| `convexity_diagnostics/` | why S1 stops sooner than AGRAPA at every null: the minimum over C costs Kelly-at-every-null bets about (K - 1)/2 nats, and costs null-free fractions very little. See its `README.md` | |

The experiments in `convexity_simulations.py`, by the manuscript's labels:

| | Experiment | In the manuscript |
|---|---|---|
| B | K = 3 UI-TS at a fixed sample size; local-search misses and convexification losses | `tab:uits`, text |
| E | K = 2: how often AGRAPA's objective along C has a second local minimum | text |
| F | K = 2 stopping times under Beta alternatives, round robin: the UI-TS with S1, S2, S3, AGRAPA and fixed bets, and PEAK and the LCB method | `fig:stopping`, text |
| G | time to minimise a convex UI-TS objective as K grows: water-filling vs interior point | `tab:timing` |
| H | perfect stratification of two-point populations: stratified UI-TS vs unstratified TSM | `fig:twopoint` |
| I | selection rules: round robin vs greedy vs oracle allocation | `tab:selection` |

### Reproduce

```bash
cd Code
python convexity_simulations.py --workers 8   # all experiments; --only selects some (--only f takes about 9 minutes on 9 workers), --reps-* shrink them
python convexity_figures.py
python convexity_peak_lcb_simulation.py && python convexity_peak_lcb_plot.py && python convexity_peak_lcb_table.py   # about 100 minutes on 9 cores; the null check takes another 50
python -m pytest tests.py
```

`python convexity_simulations.py --only bfhi --reps-b 10 --reps-f 20 --reps-h 10 --reps-i 10` is a quick smoke test.
It overwrites the CSVs in `Results/`.

### Conventions

* Sampling is with replacement and selection is eta-oblivious (round robin unless stated), so log M_t(eta) = sum_k L_k(eta_k).
* Lagged estimates: mu_hat_0 = 1/2, sd_hat_0 = 1/4, sample SD with ddof = 1 (as in `Bets.lag_welford`).
* AGRAPA uses c = 0.75; GRAPA is capped at 0.99/eta (`Bets.grapa` allows 1/eta); S1 and S2 cap the fraction at 0.9;
  the UP mixture uses a uniform prior on the fraction.
* PEAK uses c = 0.26 and a lagged mean seeded at 1/2, and is minimised exactly over the composite null by `peak_min`.
  The LCB method uses AGRAPA bets capped at c = 0.9 in each stratum, at the Sidak level 1 - (1 - alpha)^(1/K), on a
  grid of 1000 nulls. Experiment F and `convexity_peak_lcb_simulation.py` share this code.
* Stopping times use the UI-TS with the running maximum outside the minimum, max_{j <= t} min_eta M_j(eta). This
  stops at the same time as min_eta M_t(eta) without a running maximum.
* There are two UI-TS engines. `uits_convexity.run_uits` (used by `convexity_simulations.py`, K = 2 or 3) minimises
  over the lattice of points of C whose coordinates are multiples of 1/200, and takes the reference null for S1 and S2
  to be the lattice minimiser of the current I-TSM from the first draw on; its S2 bets the Taylor fraction at the
  prior values mu_hat_0, sd_hat_0 on the first draw. `utils.waterfill_uits` (used by the other `convexity_*` scripts,
  any K) minimises exactly by water-filling, keeps the reference null at (eta_0, ..., eta_0) until every stratum has
  `n_burn = 2` draws, and sets the first fraction of S1 and S2 to 0.

### Strategy names in the code

| Code | Note |
|---|---|
| `kelly_ref` | S1: predictable Kelly fraction at the estimated least-favourable null (the current minimiser of the objective) |
| `taylor_ref` | S2: Taylor (AGRAPA-style) approximation to S1 |
| `up` | S3: universal-portfolio mixture over the fraction |
| `fixed`, `agrapa`, `grapa`, `binary_kelly`, `alpha`, `negexp` | the repository's rules |
| `peak`, `lcb` | PEAK and the LCB method, the competitors that are not UI-TSs |
| `selection="greedy"` in `run_uits` | argmax of mean + 2 max(sd, 0.05)/sqrt(n) of the per-draw log-growth of the hindsight Kelly bet at the lagged minimiser |

`uits_convexity.py` imports `kelly_fraction`, `taylor_fraction`, `growth_at`, `FractionObjective`, `MixtureObjective`
and `waterfill_min` from `utils.py`. Its lattice engine, vectorised bets, UP quadrature (`log_wealth_up`) and convex
envelopes are specific to the note's figures and stay there; `tests.py::test_uits_convexity_rules_match_bets` checks
the vectorised bets and the UP quadrature against `utils.Bets`.

### New in `Code/utils.py`

| Function | What it does |
|---|---|
| `kelly_fraction(x_past, eta_ref, c_max)` | predictable Kelly fraction at a reference null (S1 in the note) |
| `taylor_fraction(mu_hat, sd_hat, eta_ref, c_max, sd_min)` | its second-order (AGRAPA-style) approximation (S2) |
| `Bets.kelly_reference`, `Bets.taylor_reference` | bets `c_i / eta` from those fractions, for use with `mart` like any other `Bets` function; kwarg `eta_ref` (a float, or one reference null per draw) |
| `up_log_mart(x, eta, prior)` | exact log of the universal-portfolio mixture over the fraction (S3), vectorised over `eta` |
| `FractionObjective`, `MixtureObjective` | the separable log I-TSM objectives for S1/S2 and S3 |
| `waterfill_min(obj, w, eta_0)` | minimises a separable convex objective over C by water-filling; handles strata that never bet, where the interior-point solve in `convex_uits` can fail |
| `growth_at`, `Allocations.greedy_kelly_hindsight` | greedy selection: UCB on the hindsight Kelly growth rate at the previous minimising null |
| `PeakObjective`, `peak_min(obj, w, eta_0)` | PEAK's per-stratum log capital, and the exact minimum of its averaged capital over the composite null `w . m <= eta_0` for any K (by the KKT conditions; `peak_uits` is a grid search for K = 2) |
| `waterfill_uits(x, N, allocation_func, strategy, ...)` | UI-TS driver with the same inputs and outputs as `convex_uits`, for strategies `"inverse"`, `"kelly_ref"`, `"taylor_ref"` and `"up"`. The reference null is `(eta_0, ..., eta_0)` until every stratum has `n_burn` draws (default 2), then the previous minimizer |

Everything else in `utils.py` is unchanged, except for the predictability fix to `Bets.universal_portfolio` described
above, and two changes to `banded_uits`:

- A new `running_max` argument. Its default, `True`, keeps the old behavior: the running maximum is taken inside the
  minimum over etas. `False` returns the raw `min_eta M_t(eta)`, which is the convention of `waterfill_uits`.
- The minimum over each band is taken over all of its vertices, not just the first two. Bands from
  `construct_eta_bands` (K = 2) give the same results as before. For K > 2, a band can be any polytope in C, given by
  its vertices, such as the triangles that `convexity_timing.py` uses for K = 3.
