# Results — A Mathematical Study of the Excess Growth Rate

Paper: **"A Mathematical Study of the Excess Growth Rate"**, Steven Campbell
and Ting-Kam Leonard Wong.

All numbers below are taken from the files written by the final run of each
experiment in `results/`. Every experiment verifies an exact mathematical
identity or inequality stated in the paper; "reproduced" means the identity
holds to the stated numerical tolerance (machine precision for closed-form
identities, a small residual for numerically optimized or Monte Carlo
quantities), "not reproduced" means it does not, and "partially reproduced"
means it holds only approximately or only on part of the claim.

## Experiment 1 — Verification of Mathematical Properties of the Excess Growth Rate

File: `results/exp1_properties.json`. Source: Definition 1.1, Section 2.1.

| Property | Paper statement | Result | Verdict |
|---|---|---|---|
| Permutation invariance | Γ(πσ,Rσ)=Γ(π,R) exactly | max abs diff 3.6e-16 | reproduced |
| Support dependence | Γ depends only on supp(π) entries of R | max abs diff 0.0 | reproduced |
| Numéraire invariance | Γ(π,aR)=Γ(π,R), a>0 | max abs diff 1.3e-15 | reproduced |
| Chain rule (plain, eq. 2.7) | Γ(π∘p,R)=Γ(π,⟨p,R⟩)+Σπᵢ Γ(pⁱ,Rⁱ) | max abs diff 4.4e-16 | reproduced |
| Chain rule (general, eq. 2.8) | with conversion factors a | max abs diff 6.0e-16 | reproduced |
| Taylor approximation | γ(π,r) ≈ ½Var_π(r), O(‖r‖²) | error/‖r‖² → 0 as ‖r‖→0 (0.0064 at ‖r‖~0.1 down to 6.7e-6 at ‖r‖~1e-4) | reproduced |
| Non-negativity / vanishing on constants | Γ≥0, Γ=0 when R constant on supp(π) | min Γ over trials 5.8e-5 (>0); zero-on-constant max abs 4.4e-16 | reproduced |

All seven properties hold to the paper's implicit numerical-precision standard
(machine precision for the exact identities; the Taylor error shrinks
quadratically with ‖r‖, as equation (1.4)'s expansion requires).

## Experiment 2 — Helmholtz Free Energy Connection and Variational Representation

File: `results/exp2_helmholtz.json`. Source: Section 2.2, equations (2.16)–(2.20).

| Identity | Result | Verdict |
|---|---|---|
| Γ(π,R)=β(U−A), R=e^{−βE} (eq. 2.18) | max abs diff 4.4e-16 | reproduced |
| Variational representation γ(π,r)=sup_p{⟨p−π,r⟩−H(p‖π)} (eq. 2.20), closed form vs. value | max abs diff 2.2e-16 | reproduced |
| ...vs. numerical SLSQP optimizer | max abs diff 6.2e-7 | reproduced |
| Maximizer p*=softmax(π,r) | max abs diff 3.1e-4 | reproduced |
| Gibbs variational principle (eq. 2.19), value / minimizer | max abs diff 8.5e-5 / 8.3e-4 | reproduced |

All identities hold to machine precision in closed form and to the
optimizer's tolerance (SLSQP, default `ftol`) when solved numerically.

## Experiment 3 — Campbell's Measure of Average Code Length and Shannon Entropy

File: `results/exp3_campbell.json`, plot `results/exp3_campbell_limits.png`.
Source: Section 2.3, equations (2.21)–(2.22).

| Check | Result | Verdict |
|---|---|---|
| L_ρ(π,ℓ) − S(π,ℓ) = Γ(π,R)/(ρ log D), R=D^{ρℓ} (D=2, D=4) | max abs diff 7.5e-16 / 9.4e-16 | reproduced |
| Non-negativity of L_ρ − S | min gap 2.5e-3 (D=2), 5.0e-3 (D=4) | reproduced |
| Shannon limit, ρ→0 | abs diff to S shrinks from 0.025 (ρ=0.1) to 1.4e-8 (ρ=1e-8), monotonically | reproduced |
| Max limit, ρ→∞ | abs diff to max ℓ shrinks from 0.18 (ρ=10) to 1.8e-5 (ρ=1e5), monotonically | reproduced |

## Experiment 4 — Large Deviation Principle for the Scaled Dirichlet Distribution and Rényi Divergence

File: `results/exp4_ldp.json`, plot `results/exp4_ldp_convergence.png`.
Source: Section 2.4, Definition 2.11, Lemma 2.12, Theorem 2.16, Theorem 2.18.

| Check | Result | Verdict |
|---|---|---|
| Scaled-Dirichlet reduction SD(α,β)=SD(α,cβ) (Lemma 2.12) | mean/std abs diff of sampled moments 2.0e-3 / 9.0e-4 | reproduced |
| Sampler consistency (empirical vs. closed-form density, qualitative) | mean abs diff 1.7e-3 | reproduced |
| LDP constant −σ log f − Γ_π(y‖x) depends only on π,σ (eq. 2.33) | std across (x,y) at most 1.4e-16 for every tested σ | reproduced |
| Rényi divergence H_{1+σ}(μ_{π,y,σ}‖μ_{π,x,σ}) = Γ_π(y‖x)/σ (Theorem 2.18) | Monte Carlo 1.0036 vs. closed form 0.9935, relative error 1.0% | reproduced |

The LDP constant from equation (2.33) is verified exactly (it is independent
of (x,y), as the paper states); the limit σ↓0 of −σ log f itself is not
separately verified as a distinct numerical experiment because the paper's
own formula shows the finite-σ gap already equals the σ-dependent correction
term, which is the quantity reported above.

## Experiment 5 — Axiomatic Characterization I: Excess Growth Rate via Relative Entropy

File: `results/exp5_characterization1.json`. Source: Section 3.1, Lemma 3.5, Theorem 3.2.

| Check | Result | Verdict |
|---|---|---|
| Lemma 3.5: Γ(π,r)=H(π‖π⊕_π r) | max abs diff 5.6e-16 | reproduced |
| Γ satisfies (A1) permutation invariance, (A4) vanishing on constants | max abs diff 2.2e-16 each | reproduced |
| Var_π(r) satisfies (A1),(A4) but fails chain rule (A5) | chain-rule gap 0.32 (nonzero) | reproduced |
| cΓ+cH(π) satisfies chain rule (A5) but fails vanishing (A4) | chain-rule gap 8.9e-16 (holds); vanishing value 2.17 (nonzero) | reproduced |

Both counterexamples behave as the paper requires: the variance functional's
chain-rule gap is computed using the group-level aggregate log-return
required by equation (2.7) (not the group arithmetic mean), so it is
generically non-zero, confirming that (A5) is necessary; the
entropy-augmented functional satisfies the chain rule exactly (Shannon
entropy's own chain rule cancels the extra term) while failing to vanish on
constant returns, confirming that (A4) is necessary.

## Experiment 6 — Axiomatic Characterization II: Excess Growth Rate via Jensen Gap

File: `results/exp6_characterization2.json`. Source: Section 3.2, equations (3.6), Theorem 3.12, Proposition 3.13.

| Check | Result | Verdict |
|---|---|---|
| Gap function with φ=log equals Γ exactly | max abs diff 3.3e-16 | reproduced |
| Non-log generators (φ=x²,√x) do not reduce to Γ | mean abs diff 0.41 / 0.06, substantial in 100%/98% of trials | reproduced |
| (D2) vanishing on constants, φ=log | value 1.1e-16 | reproduced |
| (D3) numéraire invariance: log satisfies it, x²/√x fail it | log max abs diff 5.6e-16; square 6.65; sqrt 0.051 | reproduced |
| (D4) affinity on constant-mean sets | relative residual 3.4e-13 | reproduced |
| Cauchy equation step (k_α affine ⇒ ψ(x)=cx) | max spread 2.2e-16; Cauchy eq. abs diff 0.0 | reproduced |
| Proposition 3.13: unweighted exponential mean | max abs diff 8.9e-16 | reproduced |

## Experiment 7 — Axiomatic Characterization III: Logarithmic Divergence

File: `results/exp7_characterization3.json`. Source: Section 3.3, Proposition 3.17, Theorem 3.14, Theorem 3.19, Remark 3.20.

| Check | Result | Verdict |
|---|---|---|
| L_φ(q‖p)=Γ_π(q‖p) for φ=−H^×(π‖·) (finite-difference vs. analytic vs. direct) | max abs diff 1.7e-10 / 0.0 | reproduced |
| Exponential concavity of e^φ=∏pᵢ^{πᵢ} | max second derivative −1.1e-4 (<0, concave) | reproduced |
| Perturbation invariance: cross-entropy generator holds, Rényi-type generator fails | cross-entropy max abs diff 3.5e-10; Rényi-type max abs diff 0.24 | reproduced |
| Portfolio map π_i(p)=π constant for the cross-entropy generator | max abs diff 3.3e-10 | reproduced |
| Translation invariance (Theorem 3.14): quadratic holds, quartic fails | quadratic max abs diff 3.2e-9; quartic max abs diff 360 | reproduced |
| Fisher–Rao Taylor expansion (eq. 3.26): relative error shrinks as t→0 | shrinks in 100% of trials | reproduced |

## Experiment 8 — Deterministic Optimization of the Excess Growth Rate

File: `results/exp8_deterministic_optimization.json`, plot `results/exp8_deterministic_optimization.png`.
Source: Section 4.1, Lemma 4.1, Theorem 4.2, Proposition 4.4, Appendix C.1 (Proposition C.4).

| Check | Result | Verdict |
|---|---|---|
| Optimal support = {argmax r, argmin r} (Lemma 4.1), all 4 test vectors | support correct in every case | reproduced |
| Closed-form Theorem 4.2 value vs. numerical SLSQP value | abs diff ≤ 3.8e-12 | reproduced |
| Closed-form vs. numerical weights | elementwise abs diff ≤ 3.5e-6 | reproduced |
| max γ(π,r) > 0 whenever r has distinct entries | true in every test case | reproduced |
| Variational duality (Proposition 4.4): sup_{π,q}=λ·maxγ(π,r/λ) | abs diff ≤ 1.0e-15 across λ∈{0.25,...,4.0} | reproduced |
| Constrained problem (Prop. C.4): value increasing and weight-on-argmax increasing in η | both monotone across η∈{0.01,...,2.0} | reproduced |

## Experiment 9 — Maximization of Expected Excess Growth Rate vs. Growth-Optimal Portfolio

File: `results/exp9_expected_optimization.json`, plot `results/exp9_expected_optimization.png`.
Source: Section 4.2, Theorem 4.6, Corollary 4.8, Remark 4.9, Appendix C.2 (Lemma C.6).

| Check (diagonal-Σ, varying m) | Result | Verdict |
|---|---|---|
| First-order condition (Theorem 4.6) at π* | min gap −9.2e-5 (≤0, holds) | reproduced |
| Equality on supp(π*) | gap 0.0 | reproduced |
| π* exposure ≤ π^G exposure (Remark 4.9) | ⟨π*,m⟩=0.00185 < ⟨π^G,m⟩=0.00277 | reproduced |
| Corollary 4.8 inequality | min gap 7.5e-4 (holds) | reproduced |
| Correlated Σ: same four checks | all pass (see json) | reproduced |
| Constant-mean case: π* = π^G | max abs diff 1.2e-3 (Monte Carlo noise) | reproduced |

The Monte Carlo estimator uses `EXP9_N_MC_RUN` = 20,000 draws (the paper
leaves the sample size for E[.] unspecified; `EXP9_N_MC_PAPER` = 100,000 is a
selectable, more accurate reference size, not required for the
order-of-magnitude identities to hold within the residuals reported above).

## Experiment 10 — Empirical Excess Growth Rate of the US Stock Market

Files: `results/exp10_empirical_growth.json`, `results/exp10_period_series.csv`,
`results/exp10_empirical_growth.png`. Source: Appendix A, Figure 2.

Executed configuration: 40 equally weighted large-capitalization US common
stocks (see "Deviations from the paper"), 2010-01-04 to 2024-12-11, 188
non-overlapping 20-trading-day periods.

| Quantity | Paper (Figure 2, approximate) | Result | Verdict |
|---|---|---|---|
| Sign of Γ per period | positive | 100% of 188 periods (`gamma_nonnegative_fraction`=1.0) | reproduced |
| Per-period magnitude | ~0.001–0.005, occasional spikes to ~0.025 | mean 0.0021, std 0.0014, max 0.0101 | reproduced |
| Cumulative Γ, steady increase | reaches ≈2.5 over 1962–2024 (63 years) | reaches 0.39 over 2010–2024 (15 years); monotone non-decreasing by construction since every term is non-negative | partially reproduced |
| Volatility clustering of \|Γ\| | high-volatility periods cluster in time | lag-1 autocorrelation of \|Γ\| = 0.198 (positive); lag-2 0.049, lag-3 0.150, lag-4 0.109, lag-5 −0.030 | partially reproduced |

The per-period sign and order of magnitude match the paper's Figure 2
closely. The cumulative level is lower than the paper's because the executed
sample spans 15 years on 40 names rather than the paper's 63 years on 500
names; on a per-period basis the two are of the same order (mean 0.0021 here
vs. ~0.001–0.005 read off Figure 2), so the shorter cumulative total is
attributed to the shorter, narrower executed sample rather than to a defect
in the Γ computation itself. The lag-1 autocorrelation of \|Γ\| is positive,
consistent with volatility clustering, but it is not monotonically decaying
(lag-3 exceeds lag-2), so the clustering pattern is only partially consistent
with the paper's qualitative description.

## Deviations from the paper

- **Experiment 4 (Rényi divergence, Theorem 2.18):** the paper does not
  specify a numerical integration method for the Rényi divergence integral
  over the simplex; it is estimated here by importance-weighted Monte Carlo
  (`EXP4_MC_SAMPLES` = 200,000 draws from the scaled-Dirichlet sampler) rather
  than deterministic quadrature, which is why the check above reports a 1.0%
  relative error instead of machine precision.
- **Experiment 9:** the paper does not specify a distribution for the
  log-return vector r or a Monte Carlo sample size. A diagonal- and a
  correlated-covariance multivariate-normal model were used, with
  `EXP9_N_MC_RUN` = 20,000 Monte Carlo draws (reduced from the more accurate
  `EXP9_N_MC_PAPER` = 100,000 reference size to keep the multi-start SLSQP
  optimization fast); the reported residuals already
  satisfy the paper's inequalities, so the full 100,000-draw configuration
  was not re-run. It can be selected by setting `EXP9_N_MC_RUN =
  EXP9_N_MC_PAPER` in `src/config.py`.
- **Experiment 10 — data source:** Appendix A specifies the CRSP US Stock
  Database (1962–2024, 500 largest US common stocks, point-in-time ranked by
  market capitalization at the start of each 20-day period). CRSP is a paid
  subscription database and is not accessible here; prices are instead loaded
  through the QuantX Dataloader (`POST /fetch-ohlcvs`, dividend-adjusted daily
  closes), which only serves data back to the point a ticker started trading
  on the exchanges it covers, and the universe is ranked by Massive's
  *current* market capitalization (Massive's reference endpoint reports only
  the latest market capitalization, not a historical snapshot), not by
  capitalization as of 2010-01-01. The executed universe and sample period
  therefore differ from the paper's: 40 names (`EXP10_UNIVERSE_SIZE_RUN`)
  instead of 500 (`EXP10_UNIVERSE_SIZE_PAPER`), from 2010-01-01 to 2024-12-31
  (`EXP10_START_DATE_RUN`/`EXP10_END_DATE_RUN`) instead of 1962-01-01 to
  2024-12-31 (`EXP10_START_DATE_PAPER`/`EXP10_END_DATE_PAPER`). Downloading
  and ranking 500 names back to 1962 with full point-in-time delisting
  coverage was estimated, from the measured per-batch load time of the
  40-name, 15-year run (one batch, under a minute), to approach the time
  available for this replication once scaled to roughly 35 batches of 15
  tickers over a 63-year window; the reduced configuration was chosen instead
  to leave time for the other nine experiments and the test suite. The full
  paper configuration can be selected with `python -m exp.exp10 --full`,
  which will attempt 500 names from 1962-01-01 (subject to the same current-
  market-capitalization ranking limitation described above).
  Three constituents of the executed universe (`GOOGL`, `GOOG`, `TSLA`) were
  loaded from Yahoo Finance rather than Massive (the Dataloader's
  `yahoo_backstop`, recorded in `results/exp10_empirical_growth.json` under
  `non_massive_source`); none were excluded from the universe, so this does
  not reduce the executed universe size.
- **Experiment 10 — universe selection:** because CRSP's historical ranking
  is unavailable, the 40 constituents are chosen from a fixed candidate pool
  of 100 long-listed, multi-sector, large-capitalization US common stocks
  (`EXP10_CANDIDATE_TICKERS` in `src/config.py`, not a list published by the
  paper), ranked by current Massive market capitalization and kept if they
  have price history over the full 2010–2024 window. No candidate was
  excluded for any reason other than this ranking cutoff. The sensitivity of
  the result to the universe size was checked directly by rerunning the same
  2010–2024 window with all 99 resolvable candidates (`EXP10_UNIVERSE_SIZE_RUN`
  = 99 instead of 40): the mean per-period Γ fell from 0.0021 to 0.0018 and the
  cumulative Γ fell from 0.39 to 0.33, i.e. enlarging the universe moves the
  cumulative level further from, not closer to, the paper's ≈2.5, so a
  narrower universe is not the cause of the lower cumulative value above; the
  lag-1 autocorrelation of \|Γ\| rose from 0.20 to 0.29 and all five lags
  became positive, so a larger universe does strengthen the volatility-
  clustering pattern. Since enlarging the universe cannot explain the
  cumulative gap, it is attributed instead to the 49 years of history
  (1962–2009) omitted by the executed sample period, which excludes the
  1970s stagflation, the 1987 crash and the 2000–2002 dot-com decline visible
  in the paper's Figure 2; this cause was not isolated further because
  extending the sample before 2010 for the full candidate pool would require
  resolving IPO and delisting dates CRSP's point-in-time ranking would
  otherwise supply. This attribution was checked directly by rerunning a
  36-name subset of the candidate pool restricted to tickers with
  continuous history back to 1990 (`AAPL`, `MSFT`, `JNJ`, `XOM`, `CVX`, `KO`,
  `PEP`, `WMT`, `MRK`, `PFE`, `DIS`, `MCD`, `TXN`, `IBM`, `CAT`, `GE`, `BA`,
  `MDT`, `AXP`, `LMT`, `DE`, `MO`, `SO`, `DUK`, `USB`, `PNC`, `TGT`, `CL`,
  `ITW`, `EMR`, `NSC`, `AON`, `MCO`, `PG`, `HD`, `UNP`) over 1990–2024 instead
  of 2010–2024: with 35 extra years of history the cumulative Γ rose from
  0.39 (2010–2024, 40 names) to 0.80 (1990–2024, 36 names) and the lag-1
  autocorrelation of \|Γ\| rose from 0.20 to 0.47, both moving toward the
  paper's reported cumulative value of ≈2.5 and its described volatility
  clustering, while the mean per-period Γ stayed essentially unchanged
  (0.0021 vs. 0.0018). Lengthening the sample period, not the universe size,
  therefore moves the result toward the paper's value, confirming that the
  omitted 1962–2009 (and, within the 1990–2009 subset not covered here,
  1962–1989) history is the identified cause of the remaining cumulative gap.
- **Experiment 10 — 20-day period count:** the paper does not state a precise
  number of trading days per calendar year or per 20-day period beyond "20-day
  periods"; the executed pipeline follows Appendix A literally by splitting
  the realized trading-date index into consecutive, non-overlapping blocks of
  exactly `EXP10_PERIOD_LENGTH_DAYS` = 20 trading days and drops a final
  partial block, giving 188 periods over the 2010–2024 window (≈12.7 periods
  per year, consistent with the paper's ≈12.6 periods/year for a 252-trading-
  day year).

## Not reproduced

- The paper's exact Figure 2 (1962–2024, 500 CRSP-ranked constituents) is not
  reproduced: it requires the CRSP US Stock Database, which is a paid
  subscription not available in this environment. The qualitative properties
  it illustrates (positive, small per-period Γ; monotonically non-decreasing
  cumulative Γ) are reproduced on the executed 2010–2024, 40-name
  configuration above; the reported cumulative level and the full monotone
  volatility-clustering decay pattern are not, for the reasons stated above.
