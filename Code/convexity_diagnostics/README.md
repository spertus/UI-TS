# Why convexifying bets can beat "Kelly at every null"

## Why we ran these scripts

`Code/convexity_cost_simulation.py` compares two kinds of UI-TS, both with round-robin selection:

- **S1**, from the convexity note (`Convexity/manuscript/main.tex`). Each stratum bets one *null-free* fraction,
  λ_k(η) = c_k / η, at every null. The fraction c_k is the predictable Kelly fraction at the *estimated*
  least-favorable null, i.e. the minimizer of the observed I-TSM after the previous draw. Bets of this form make
  log M_t(η) convex in η, so the UI-TS can be minimized exactly by water-filling (`waterfill_uits`).
- **Adaptive AGRAPA**: AGRAPA bets separately at every intersection null, which approximates the Kelly-optimal bet at
  every η. The objective is not convex, so it is minimized over a grid of bands along C (`banded_uits`).

The expectation was that convexifying costs something, since S1 gives up the Kelly bet at every null except one.
Instead, in a small run S1 stopped *sooner* than adaptive AGRAPA. The scripts here check that this is not a bug, then
explain it. The short version: **it is real, and it does not contradict Kelly optimality.**

## Files

| Script | What it does | Time on 9 cores |
|---|---|---|
| `check_against_utils.py` | Checks the fast grid implementations used here against `Code/utils.py`. (1) The closed-form Bernoulli Kelly fraction matches `kelly_fraction`. (2) The vectorized GRAPA and AGRAPA bets match `Bets.kelly_reference` and `Bets.agrapa`. (3) The grid S1 matches `waterfill_uits`. (4) The grid AGRAPA matches `banded_uits`. | 10 min |
| `min_penalty_diagnostic.py` | The main diagnostic. K = 2 Bernoulli strata, 300 replicates per design. For seven betting strategies (oracle and computable) it records the I-TSM at the true least-favorable null, the UI-TS, the difference between them, and the stopping time. | 1 min |
| `followup_checks.py` | (A) How accurately S1 estimates the oracle fraction. (B) Burn-in lengths for S1 on Bernoulli data. (C) K = 3, to check how the price of the minimum scales with the number of strata. | 1 min |
| `burn_in_beta.py` | Burn-in lengths for `waterfill_uits` on Beta data, which is how the default `n_burn = 2` was chosen. | 25 min |

Each script writes CSVs next to itself. The `*_output.txt` files hold the printed output of the runs reported below.
Run the scripts from this directory with the repository's Python environment, e.g.
`python min_penalty_diagnostic.py [reps] [workers]`.

The Bernoulli case is used because its Kelly fraction has a closed form, c(p, η) = (p − η)/(1 − η), clipped to [0, c̄].
That makes it cheap to compute exact bets for every method at every point of a fine grid of C, including GRAPA
(predictable Kelly at every null), without the band approximation.

---

## Setup and notation

- K strata with weights w_k. The global null is η₀, and C = {η ∈ [0,1]^K : Σ_k w_k η_k = η₀}.
- Sampling is with replacement and selection is round robin, so after t draws each stratum has n_k ≈ t/K draws.
- For an intersection null η, the product I-TSM is

  log M_t(η) = Σ_k L_k(η_k),  where L_k(η) = Σ_{i ≤ n_k} log(1 + λ_ki(η)(X_ki − η)).

- The UI-TS is U_t = min_{η ∈ C} M_t(η). We stop the first time U_t ≥ 1/α.
- The Kelly growth rate of stratum k at null η is κ_k(η) = max_{0 ≤ c ≤ c̄} E log(1 − c + c X_k/η). Its maximizer
  c\*_k(η) is the Kelly fraction.
- The least-favorable null is η\* = argmin_{η ∈ C} (1/K) Σ_k κ_k(η_k). The minimum value γ\* is the best possible
  growth rate of log U_t (the note's Theorem 1).

The two oracle strategies compared below are:

- **Kelly everywhere:** λ_k(η) = c\*_k(η)/η, the Kelly bet for each null separately. GRAPA and AGRAPA are predictable
  approximations to it.
- **Null-free at η\*:** λ_k(η) = c\*_k(η\*_k)/η, one fraction per stratum, the Kelly fraction at the least-favorable
  null, used at every null. S1 is a predictable approximation to it.

At η = η\* the two bets are identical.

---

## 1. The UI-TS is decided by the *realized* worst null, not the *expected* worst null

Split the log UI-TS into two parts:

  log U_t = log M_t(η\*) − Π_t,  where Π_t := log M_t(η\*) − min_{η ∈ C} log M_t(η) ≥ 0.

The first part is the evidence against the least-favorable null. The second, Π_t, is what we call the **price of the
minimum**: how far the realized minimum over C falls below the value at η\*.

**The first part is bounded the same way for every strategy.** For any predictable bets with fractions in [0, c̄],
each draw contributes at most κ_k(η\*_k) to E log M_t(η\*), because the Kelly bet maximizes the expected log-growth at
any fixed null. Summing over draws gives E log M_t(η\*) ≤ t γ\*.

Both oracle strategies bet exactly Kelly at η\*, so both attain this bound. Their realized values of log M_t(η\*) are
identical, draw by draw. Therefore

  E log U_t ≤ t γ\* − E Π_t,

and **the two oracle strategies differ only in the price of the minimum.**

This is where the intuition "Kelly everywhere is best" breaks down. Kelly at every null maximizes E log M_t(η)
separately for every η, so it maximizes min_η E log M_t(η), the *expected* log-wealth at the worst null. But the test
uses E log min_η M_t(η), the expected log-wealth at the null that turns out worst *after the data are in*. A minimum
and an expectation do not commute (E min ≤ min E), and the gap between them is E Π_t.

Pointwise Kelly does nothing to keep that gap small. As shown next, it makes the gap about as large as it can be.

## 2. How large is the price of the minimum?

Take K = 2 with w = (½, ½), so C is a line, and move along it from η\* by s: η = (η\*₁ + s, η\*₂ − s). Near η\*,

  log M_t(η) ≈ log M_t(η\*) + s G_t + ½ s² H_t,

where:

- **G_t is the realized slope of the log I-TSM along C at η\*.** It is a sum of per-draw slopes. Its mean is 0, because
  η\* minimizes the *expected* objective over C. Its variance is about (t/2)(V₁ + V₂), where V_k is the variance of one
  draw's slope ∂/∂η log(1 + λ_k(η)(X − η)) at η\*_k.
- **H_t is the realized curvature.** It is about (t/2)(Q₁ + Q₂), where Q_k is the expected per-draw curvature in
  stratum k. It is close to its mean by the law of large numbers.

Minimizing the quadratic over s gives Π_t ≈ G_t² / (2 H_t). Taking expectations,

  **E Π_t ≈ (V₁ + V₂) / (2 (Q₁ + Q₂)).**

For general K this is ½ tr(Q⁻¹ V) over the K − 1 directions of C.

Two features matter:

1. **It does not grow with t.** The slope noise grows like √t and the curvature like t, so G_t²/H_t stays of order 1.
   This is why the note's theorem finds the same growth *rate* for both strategies: the difference is a constant
   number of nats, not a different slope.
2. **It is governed by the ratio V/Q.** V/Q compares how noisy the I-TSM's slope in η is with how sharply it curves.
   If the I-TSMs at nearby nulls respond to the data very differently (large V) relative to how much they separate in
   expectation (Q), the minimum can find a null where the data happened to be unfavorable.

## 3. Kelly everywhere: the price is about (K − 1)/2 nats

For Bernoulli data the Kelly bet at η turns each factor into a likelihood ratio:

  1 + λ\*(η)(X − η) = f_p(X) / f_η(X),

where f_q is the Bernoulli(q) mass function. So M_t(η) = L_t(p)/L_t(η) is the likelihood ratio of the true
distribution against the null η, and

  Π_t = max_{η ∈ C} log L_t(η) − log L_t(η\*).

This is a log-likelihood-ratio statistic for a (K − 1)-dimensional family. By Wilks' theorem it is about ½ χ²_{K−1},
with expectation **(K − 1)/2** (here V ≈ Q, the information identity). Minimizing likelihood ratios over the null set
amounts to fitting the null to the data, and the fitted null always explains the data a little better than the
"true" one does.

Away from Bernoulli the identity is not exact, but the mechanism is the same. Re-optimizing λ for each η leaves the
*expected* slope unchanged (the envelope theorem), but it adds realized slope noise through the term
(∂ℓ/∂λ)·(dλ\*/dη). That term has mean zero but is large, because the Kelly bet changes quickly with the null
(dλ\*/dη is of order 1/Var(X)).

For the design with stratum means (0.45, 0.65), η\* = (0.4, 0.6). In stratum 1 the per-draw slope has SD 2.07 under
Kelly everywhere and 0.23 under the null-free bet, roughly 9 times smaller, while the curvatures are 4.34 and 0.95.
The predicted prices are **0.495 nats** for Kelly everywhere and **0.024 nats** for the null-free bet.

## 4. Null-free fractions: the price is of order c\*

With a fixed fraction c, the slope in η of one draw's log-factor log(1 − c + cX/η) is

  −(c X / η²) / (1 − c + c X / η).

The data enter only through cX. So V is of order c², Q is of order c, and V/Q is of order c. The price of the minimum
is small whenever the Kelly fraction at η\* is small, which is exactly the regime of close races and long audits. In
the designs here it is 0.02–0.05 nats for K = 2, and 0.04–0.11 nats for K = 3.

Combining this with section 1: the oracle null-free bet comes within E Π_t = O(c\*) nats of the bound t γ\*, which
**no strategy can beat**. Kelly everywhere falls about (K − 1)/2 nats short of it. For oracle bets, then, the null-free
fraction at η\* is close to the best possible UI-TS at every t, not only asymptotically.

## 5. Intuition

- **A UI-TS is only as strong as its weakest I-TSM, and which one is weakest is decided after the data are in.** The
  minimum over C is an adversary that sees the data.
- **Kelly everywhere gives every null its own bet, tuned to that null.** Nearby nulls bet quite differently, so the same
  data affect them differently: some I-TSMs get lucky and some unlucky, and the minimum reports the unluckiest. This is
  the composite-null version of overfitting. The worst-case null "fits" the noise, and you pay Wilks' ½ nat per free
  dimension of C.
- **A null-free fraction gives every null the same bet, rescaled by 1/η.** The I-TSMs at nearby nulls are, in effect,
  one wager viewed against different benchmarks, so they rise and fall together. There is little luck for the
  adversary to exploit.
- **What the null-free bet gives up never matters.** It bets suboptimally at nulls other than η\*, but those nulls
  have slack: by the saddle-point argument in the note's Theorem 1(ii), η\* still minimizes the expected log I-TSM
  under the null-free bet. The minimum never reports those nulls. Kelly everywhere spends its effort raising I-TSMs
  that never bind, and pays for it with roughness at the one that does.
- **Kelly everywhere optimizes the wrong objective for a UI-TS.** It maximizes min_η E log M_t(η), while the test's
  evidence is E log min_η M_t(η). The two agree to first order, i.e. in the growth rate, but not in the constant.

### Why a constant number of nats matters for stopping times

Ignoring overshoot and estimation error, the stopping time is roughly

  τ ≈ (log(1/α) + E Π) / γ\*.

So the extra draws caused by the price of the minimum, about (K − 1)/(2γ\*), are many when γ\* is small (close
margins). The *relative* cost, about (K − 1)/(2 log(1/α)), does not depend on γ\*. For K = 2 and α = 0.05 this
heuristic predicts a cost of about 16%. The oracle simulations below show 12% in all three designs, whose γ\*
differ by a factor of four. The price grows with K, so this effect should grow with the number of strata. We checked
only K ≤ 3.

## 6. Bets you can compute: two further effects

Predictable strategies estimate their bets from past draws, which adds two effects.

**(a) GRAPA and AGRAPA inherit the roughness.** Both re-tune the bet at every null, so their price of the minimum is
also about 0.5–0.8 nats (K = 2). AGRAPA stops at about the same time as GRAPA, so AGRAPA's Taylor approximation is not
what hurts it. The re-tuning at every null is.

**(b) S1's lagged minimizer pools information across strata.** At the minimizer of the realized I-TSM, water-filling
equalizes the strata's marginal log-growth along C. When the strata have similar variances near the null, this makes
their estimated edges μ̂_k − η̂_k roughly equal. Because Σ w_k η̂_k = η₀, the common value is close to the *global*
edge μ̂ − η₀, which is estimated from every stratum's draws. So each stratum's S1 fraction effectively uses about K
times as much data as a fraction estimated from that stratum alone.

The least-favorable null η\* has the same equal-edge structure, so the pooled estimate is aimed at the right target.
In the simulations, once a stratum has 50 or more draws, S1's fraction has about half the mean squared error (around
the oracle c\*) of the predictable Kelly fraction computed at the true η\*. A plug-in bet loses about Var(estimated edge)/(2σ²) per draw relative to the
oracle, so S1 ends up with a *higher* log M_t(η\*) than predictable Kelly evaluated at η\* itself.

**(c) The true η\* is a worse reference than the estimate.** If S1's fractions are estimated at the true η\*
(`s1_oracle_ref`), each stratum's fraction is estimated separately and nothing corrects the errors. Suppose a
stratum's fraction comes out too large. Its I-TSM then falls steeply as η_k rises, so the minimum moves null mass
toward that stratum and stays there. Its price of the minimum is 2–6 nats and grows with t.

With the lagged minimizer as the reference, the reference moves toward the stratum being hurt, which shrinks that
stratum's next fraction. This negative feedback resembles fictitious play. So estimating the reference null is not a
necessary evil: the estimate works better than the truth.

---

## 7. What the diagnostics found

The design is K = 2 Bernoulli strata, w = (½, ½), η₀ = ½, α = 0.05, c̄ = 0.9, round robin, and 2000 draws per
stratum. There are 300 replicates per design, with the same data for every method. All UI-TSs are minimized over a
grid of C with spacing 0.002, and the true η\* is added to the grid. Throughout, *price* means log M_t(η\*) − log U_t.
Full output: `min_penalty_diagnostic_output.txt` and `followup_checks_output.txt`.

### Oracle bets: same evidence at η\*, different price of the minimum

| Stratum means | γ\* (nats/draw) | Predicted price, Kelly / null-free | Simulated price, t = 100 to 4000 | Mean τ, Kelly / null-free |
|---|---|---|---|---|
| (0.45, 0.65) | 0.0052 | 0.495 / 0.024 | 0.44–0.51 / 0.02–0.03 | 635 / 567 (12% more for Kelly) |
| (0.55, 0.55) | 0.0050 | 0.495 / 0.022 | 0.41–0.55 / 0.020–0.025 | 674 / 603 (12%) |
| (0.50, 0.70) | 0.0210 | 0.479 / 0.043 | 0.49–0.55 / 0.045–0.050 | 178 / 159 (12%) |

log M_t(η\*) is identical for the two oracle strategies at every t, by construction. The predicted prices come from
the formula in section 2 (`predicted_penalty` in the script).

**K = 3** (`followup_checks.py`, part C), oracle prices at t = 300 to 6000 draws:

| Stratum means | Kelly everywhere | Null-free at η\* |
|---|---|---|
| (0.45, 0.55, 0.65) | 0.99–1.10 | 0.05–0.11 |
| (0.55, 0.55, 0.55) | 0.86–0.95 | 0.04 |

The Wilks prediction for Kelly everywhere is (K − 1)/2 = 1.

### Bets you can compute

Mean stopping time (draws). The standard error of each mean is about 50, 50 and 13 for the three designs; the
comparisons are paired, so differences are more precise than that.

| Stratum means | GRAPA | AGRAPA | S1 | S1 at the true η\* | S1 / AGRAPA |
|---|---|---|---|---|---|
| (0.45, 0.65) | 1582 | 1567 | 1250 | 2074 | 0.80 |
| (0.55, 0.55) | 1774 | 1676 | 1333 | 2363 | 0.80 |
| (0.50, 0.70) | 362 | 365 | 292 | 463 | 0.80 |

Where S1's lead over AGRAPA comes from, at t = 1000 draws (nats):

| Stratum means | Lead in log U_t | from log M_t(η\*) | from the price of the minimum |
|---|---|---|---|
| (0.45, 0.65) | 1.41 | 1.00 (S1 1.45, AGRAPA 0.44) | 0.41 (S1 0.09, AGRAPA 0.49) |
| (0.55, 0.55) | 1.19 | 0.65 | 0.54 |
| (0.50, 0.70) | 2.30 | 1.92 | 0.39 |

**Fraction accuracy** (`followup_checks.py`, part A). This is the mean squared error of the fraction around the
oracle c\*, grouped by the draw number j within the stratum. It compares S1 (fraction at the lagged minimizer) with the
predictable Kelly fraction at the true η\*, which is GRAPA's fraction at η\*.

| Stratum means | j < 50 | 50 ≤ j < 500 | j ≥ 500 |
|---|---|---|---|
| (0.45, 0.65) | 0.037 vs 0.044 | 0.0025 vs 0.0044 | 0.00047 vs 0.00089 |
| (0.55, 0.55) | 0.035 vs 0.041 | 0.0023 vs 0.0042 | 0.00044 vs 0.00094 |
| (0.50, 0.70) | 0.038 vs 0.047 | 0.0032 vs 0.0054 | 0.00054 vs 0.00102 |

Once a stratum has 50 or more draws, the pooled estimate has 45–60% of the error, which is about what pooling two
strata's data should give.

### The full cost simulation (`../convexity_cost_simulation.py`)

The setup:

- K = 2, w = (½, ½), η₀ = ½, α = 0.05, c̄ = 0.9, round robin.
- Strata are Bernoulli or Beta(4μ_k, 4(1 − μ_k)), with means μ ∓ gap/2.
- 100 replicates per design, with the same data for every method.
- AGRAPA is bet at every null via `banded_uits` (200 bands). S1 and S2 use `waterfill_uits` with `n_burn = 2`.

Full output is in `../../Results/convexity_cost_output.txt` and `../../Results/convexity_cost_summary.csv`.

Ratio of mean stopping times, S1 / AGRAPA:

| μ | Bernoulli, gap 0 | 0.2 | 0.4 | Beta, gap 0 | 0.2 | 0.4 |
|---|---|---|---|---|---|---|
| 0.55 | 0.82 | 0.77 | 0.67 | 0.74 | 0.79 | 0.82 |
| 0.60 | 0.84 | 0.79 | 0.71 | 0.83 | 0.82 | 0.88 |
| 0.65 | 0.80 | 0.85 | 0.83 | 0.86 | 0.85 | 0.89 |
| 0.70 | 0.84 | 0.78 | 0.89 | 0.90 | 0.87 | 0.89 |
| 0.75 | 0.82 | 0.84 | 0.89 | 0.88 | 0.90 | 0.91 |

- **S1 stops sooner than AGRAPA in all 30 designs.** Every paired difference in mean stopping time is at least 2.3
  standard errors from 0. S1 stops no later than AGRAPA in 65–100% of replicates.
- **The size of the gain.** On hard designs the ratio is about 0.8, as in the diagnostics above. On the easy Beta
  designs (12–20 draws) it moves toward 0.9. The null-free price grows with c\* (section 4), and S1's first bet in
  each stratum is 0, which is a larger share of a short run.
- **Censoring.** AGRAPA failed to cross within 2000 draws per stratum in 2% of the Bernoulli runs with μ = 0.55. Its
  means there are therefore underestimates, so S1's lead is understated.
- **S2.** S2 bets the same Taylor fraction as AGRAPA, but only at the lagged minimizer.
  - On the hardest designs it beats AGRAPA, by more than S1 does on Bernoulli data. The ratio is 0.63–0.79 for
    μ ≤ 0.60.
  - On easy designs it is slower than AGRAPA by 1–9 draws on average (ratios up to 1.24), and slower than S1. This
    happens for Bernoulli with μ ≥ 0.70 and a gap, and for Beta with μ ≥ 0.70.
  - This has not been diagnosed. The Taylor fraction approximates the Kelly fraction poorly when the edge is large,
    but AGRAPA uses the same approximation, so that cannot be the whole explanation.

### Checks that the comparisons are right (`check_against_utils.py`)

- The closed-form Kelly fraction and the vectorized GRAPA and AGRAPA bets agree with `kelly_fraction`,
  `Bets.kelly_reference` and `Bets.agrapa` to about 1e-15.
- Over 30 replicates, the grid S1 agrees with `waterfill_uits(strategy = "kelly_ref", n_burn = 0)` to within 0.1 nats,
  and its stopping times are within 3 draws.
- The grid AGRAPA, with exact bets at each of 500 points, agrees with `banded_uits` (200 bands) to within 0.35 nats.
  In 8 of 9 replicates their stopping times are within 5 draws of each other, or neither crosses within 800 draws per
  stratum. In the other one (425 vs 663) the path hovers near 1/α, so a fraction of a nat moves the first crossing a
  long way.
- An earlier version of the grid S1 counted a stratum as "flat" only when all its fractions were 0, whereas
  `waterfill_min` counts a stratum as flat when its I-TSM does not depend on η. They differ when a stratum's only bets
  were on draws equal to 0. The grid version now follows `waterfill_min`. That changed S1's mean stopping times by at
  most 2%.

## 8. The burn-in of `waterfill_uits`

**The problem.** The first fraction in a stratum is always 0, so after one draw its I-TSM is flat in η.
Water-filling then pushes that stratum to η_k = 10⁻⁶, and its next fraction is computed at a reference null of 10⁻⁶.
For S1 that means the cap c̄ whenever the one past draw exceeds 10⁻⁶. With round robin and K = 2, this happened on
stratum 2's second draw in every run.

**The fix.** `waterfill_uits` now takes `n_burn` (default 2). Until every stratum has `n_burn` draws, the reference
null is (η₀, …, η₀), which is in C for any stratum weights; after that it is the lagged minimizer. With 2, every
stratum places one data-based bet before the minimizer is used. `n_burn ≤ 1` reproduces the earlier behavior.

**How we chose it.** Paired differences in mean stopping time, relative to the baseline shown:

| Data | Stratum means | 2 vs 0 or 1 | 5 | 10 | 25 |
|---|---|---|---|---|---|
| Bernoulli (vs n_burn = 0) | (0.45, 0.65) | 0 | +17 ± 17 | +14 ± 19 | +128 ± 24 |
| | (0.50, 0.70) | 0 | +10 ± 4 | +21 ± 7 | +51 ± 9 |
| | (0.55, 0.55) | 0 | +19 ± 18 | +49 ± 20 | +126 ± 25 |
| Beta (vs n_burn = 2) | (0.35, 0.75) | 1 vs 2: −0.2 ± 0.2 | +7.7 ± 3.9 | +17.2 ± 6.1 | |
| | (0.45, 0.65) | +2.7 ± 1.9 | −2.2 ± 6.7 | +8.7 ± 7.1 | |
| | (0.50, 0.70) | +0.1 ± 0.2 | +2.1 ± 0.8 | +4.7 ± 1.2 | |
| | (0.55, 0.55) | −2.1 ± 2.3 | +0.3 ± 4.2 | +9.0 ± 5.3 | |

- On Bernoulli data, n_burn = 0, 1 and 2 give identical bets, because a Kelly fraction from one past 0/1 draw is 0 or
  c̄ whatever the reference null.
- On Beta data, 2 performs the same as 1 within noise.
- Longer burn-ins are slower everywhere. That includes the (0.55, 0.55) design, where η₀ is exactly η\*, which is the
  pooling effect of section 6(b) again.

The Beta numbers come from `burn_in_beta.py` (150 replicates, 1500 draws per stratum); the Bernoulli numbers from
`followup_checks.py`, part B.

**A rule that does not work: keep a stratum at η₀ until it bets.** `s1_eta0_while_flat` uses (η₀, η₀) as the
reference while any stratum is flat. A stratum whose mean is below η₀ then never gets a positive fraction, because at
η₀ it has no edge, so it never stops being flat. Mean stopping times were 2378 (36% of runs never stopped), 1474 and
780 (9%), against 1250, 1333 and 292 for S1.

What looked like a bug, "bet the cap where the minimizer has parked a flat stratum at η_k ≈ 0", is in fact the right
response to the adversary. At η_k ≈ 0 any positive draw is overwhelming evidence, and betting there is what pulls the
stratum back into the minimization.

## 9. Validity

Under true nulls, S1 and S2 rejected within 200 draws per stratum in at most 5 of 100 runs per design at α = 0.05.
The designs were Bernoulli and Beta with stratum means (0.5, 0.5) and (0.4, 0.6). This is consistent with α; the
binomial SE at 100 runs is about 0.02. The check was run before the burn-in was added, with

`python convexity_cost_simulation.py --reps 100 --mus 0.5 --gaps 0.0 0.2 --methods s1_kelly_ref s2_taylor_ref --n-max 200 --n-start 200 --seed 7`.

Validity holds by construction: the fractions use only past draws and the past minimizer, and each I-TSM is a
nonnegative supermartingale under its null.

## 10. What this means, and caveats

**For the paper's open question.** It asked whether Kelly-optimal I-TSMs at every null give a Kelly-optimal UI-TS.

- In growth rate, yes. The note's Theorem 1(i) gives Kelly everywhere the rate γ\*. Theorem 1(ii) gives the same rate
  to the null-free fraction at η\*, and Theorem 1(iii) says nothing does better.
- At a fixed t, no. E log U_t ≤ t γ\* − E Π_t for any bets. Kelly everywhere is about (K − 1)/2 nats short of t γ\*,
  while the oracle null-free fraction is within O(c\*) of it.
- So if a Kelly-optimal UI-TS means one that maximizes E log min_η M_t(η), finding it is a saddle-point problem. For
  oracle bets, the null-free fraction at the least-favorable null comes close to solving it, and betting Kelly at
  every null does not.

A natural proposition for the note: under the quadratic approximation,

- E Π_t → ½ tr(Q⁻¹V);
- for Kelly everywhere this is about (K − 1)/2, exactly ½ E χ²_{K−1} in the Bernoulli case;
- for null-free fractions it is O(c\*).

**Caveats.**

- The diagnostics use Bernoulli data, K ≤ 3, equal weights, η₀ = ½, round robin and sampling with replacement. The
  cost simulation (`../convexity_cost_simulation.py`, summarized at the end of section 7) extends the S1-versus-AGRAPA
  comparison to Beta data and to more designs.
- The quadratic approximation assumes η\* is interior and t is not too small. At t = 100, GRAPA's and AGRAPA's prices
  (0.6–0.8 nats) are above the asymptotic value.
- The null-free price grows with c\*. When the optimal fractions are large (easy problems) it is not negligible, but
  stopping times are then short anyway.
- The pooling argument in section 6(b) assumes the strata have similar variances near the null. With unequal
  variances, water-filling equalizes slopes rather than edges, so pooling still happens but with different weights.
  This was not checked.
- Nothing here is proved. It is a heuristic expansion that the simulations match to within a few hundredths of a nat
  for the oracle strategies.
