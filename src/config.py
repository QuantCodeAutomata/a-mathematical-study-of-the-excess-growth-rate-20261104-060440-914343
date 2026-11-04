"""Parameters for every experiment, as module-level constants.

Each constant carries a short comment stating its meaning, its unit, and its
source: a section/equation of "A Mathematical Study of the Excess Growth
Rate" (Campbell and Wong), or "not specified in the paper" when the paper
leaves the value open.
"""

# ---------------------------------------------------------------------------
# Experiment 1: mathematical properties (Definition 1.1, Section 2.1)
# ---------------------------------------------------------------------------
EXP1_SEED = 1  # RNG seed, not specified in the paper
EXP1_DIMENSIONS = (3, 4, 5)  # portfolio sizes n used for the property checks (Section 2.1)
EXP1_N_TRIALS = 200  # random (pi, R) draws per property, not specified in the paper
EXP1_TOL = 1e-10  # numerical tolerance for exact identities, from "expected_outcomes"
EXP1_TAYLOR_SCALES = (1e-1, 1e-2, 1e-3, 1e-4)  # ||r|| scales for the Taylor check, not specified in the paper

# ---------------------------------------------------------------------------
# Experiment 2: Helmholtz free energy and variational representation (Section 2.2)
# ---------------------------------------------------------------------------
EXP2_SEED = 2  # RNG seed, not specified in the paper
EXP2_DIMENSION = 5  # state-space size n, not specified in the paper
EXP2_N_TRIALS = 50  # random (pi, E, beta, r) draws, not specified in the paper
EXP2_BETA_RANGE = (0.2, 3.0)  # inverse-temperature sampling range, not specified in the paper
EXP2_TOL = 1e-8  # tolerance for the exact identities (2.18)-(2.20)

# ---------------------------------------------------------------------------
# Experiment 3: Campbell's measure of average code length (Section 2.3)
# ---------------------------------------------------------------------------
EXP3_DIMENSION = 5  # alphabet-distribution size n, matches implementation_notes example
EXP3_D_VALUES = (2, 4)  # code alphabet sizes D (binary, DNA), from implementation_notes
EXP3_ELL = (1, 2, 3, 4, 5)  # codeword lengths, from implementation_notes example
EXP3_RHO_VALUES_LOG10 = (-2.0, 2.0, 25)  # (log10 min, log10 max, count) grid of rho in [0.01, 100]
EXP3_SEED = 3  # RNG seed for the random pi used, not specified in the paper

# ---------------------------------------------------------------------------
# Experiment 4: scaled Dirichlet LDP and Renyi divergence (Section 2.4)
# ---------------------------------------------------------------------------
EXP4_SEED = 4  # RNG seed, not specified in the paper
EXP4_DIMENSIONS = (2, 3, 4)  # simplex dimensions n used for the checks
EXP4_SIGMAS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003)  # noise-parameter sequence sigma -> 0; the paper states the limit sigma -> 0 but not a concrete numerical range
EXP4_MC_SAMPLES = 200000  # Monte Carlo sample size for the Renyi-divergence estimator, not specified in the paper
EXP4_REDUCTION_SAMPLES = 50000  # samples used to check the Dirichlet reduction (Lemma 2.12), not specified in the paper

# ---------------------------------------------------------------------------
# Experiment 5: Characterization I via relative entropy (Section 3.1)
# ---------------------------------------------------------------------------
EXP5_SEED = 5  # RNG seed, not specified in the paper
EXP5_DIMENSION = 4  # portfolio size n for the axiom checks
EXP5_N_TRIALS = 50  # random (pi, r) draws for Lemma 3.5 and the axiom checks
EXP5_TOL = 1e-8  # tolerance for the identities of Lemma 3.5

# ---------------------------------------------------------------------------
# Experiment 6: Characterization II via the Jensen gap (Section 3.2)
# ---------------------------------------------------------------------------
EXP6_SEED = 6  # RNG seed, not specified in the paper
EXP6_DIMENSION = 3  # portfolio size n, Section 3.2 uses a fixed small n
EXP6_N_TRIALS = 50  # random (pi, R) draws per generator
EXP6_ALPHA_VALUES = (0.3, 0.7, 1.5, 2.5)  # numeraire-rescaling factors alpha used to test (D3)

# ---------------------------------------------------------------------------
# Experiment 7: Characterization III, logarithmic divergence (Section 3.3)
# ---------------------------------------------------------------------------
EXP7_SEED = 7  # RNG seed, not specified in the paper
EXP7_DIMENSION = 3  # simplex dimension n used in Figure 1 of the paper
EXP7_N_TRIALS = 50  # random (p, q, h) draws for the perturbation-invariance check
EXP7_FD_STEP = 1e-6  # finite-difference step for gradient checks, not specified in the paper
EXP7_TAYLOR_T = 1e-3  # step size t for the Fisher-Rao Taylor expansion (Remark 3.20), not specified in the paper

# ---------------------------------------------------------------------------
# Experiment 8: deterministic optimization of the excess growth rate (Section 4.1)
# ---------------------------------------------------------------------------
EXP8_R_VECTORS = (
    (0.1, 0.3, 0.5, 0.7, 0.9),  # from implementation_notes
    (-0.2, 0.0, 0.05, 0.4),
    (-1.0, -0.3, 0.2, 0.6, 1.2),
    (0.02, 0.021, 0.5, -0.3),
)  # log-return vectors r used for Theorem 4.2 / Proposition 4.4, not specified in the paper beyond the first
EXP8_LAMBDA_VALUES = (0.25, 0.5, 1.0, 2.0, 4.0)  # entropy-penalty weights lambda for Proposition 4.4
EXP8_ETA_VALUES = (0.01, 0.05, 0.1, 0.3, 0.6, 1.0, 2.0)  # entropy bounds eta for the constrained problem (C.1)

# ---------------------------------------------------------------------------
# Experiment 9: expected excess growth rate maximization (Section 4.2)
# ---------------------------------------------------------------------------
EXP9_SEED = 9  # RNG seed, not specified in the paper
EXP9_DIMENSION = 4  # number of assets n, not specified in the paper
EXP9_N_MC_PAPER = 100000  # Monte Carlo sample size recommended in implementation_notes
EXP9_N_MC_RUN = 20000  # Monte Carlo sample size used in the executed configuration (runtime reduction)
EXP9_N_TEST_PORTFOLIOS = 25  # random test portfolios for the first-order condition (Theorem 4.6)

# ---------------------------------------------------------------------------
# Experiment 10: empirical excess growth rate of the US stock market (Appendix A)
# ---------------------------------------------------------------------------
EXP10_START_DATE_PAPER = "1962-01-01"  # paper's sample start (Appendix A, footnote 22 / Figure 2 axis)
EXP10_END_DATE_PAPER = "2024-12-31"  # paper's sample end (Appendix A)
EXP10_UNIVERSE_SIZE_PAPER = 500  # "500 largest stocks", Appendix A
EXP10_PERIOD_LENGTH_DAYS = 20  # non-overlapping period length in trading days, Appendix A
EXP10_WEIGHTING = "equal"  # pi = e_bar_500, Appendix A
# Executed configuration: CRSP is a paid database unavailable here, so the universe and
# sample period are narrowed as described in results/RESULTS.md (Deviations from the paper).
EXP10_START_DATE_RUN = "2010-01-01"  # executed sample start
EXP10_END_DATE_RUN = "2024-12-31"  # executed sample end
EXP10_UNIVERSE_SIZE_RUN = 40  # executed number of equally weighted constituents
# Candidate pool of actively traded large-capitalization US common stocks, not specified
# in the paper. Massive's reference endpoints expose current, not historical, market
# capitalization (results.market_cap is "most recent close times weighted shares
# outstanding"), so the paper's point-in-time ranking of the 500 largest stocks by CRSP
# market capitalization cannot be reconstructed for 2010; instead the executed universe
# ranks this fixed candidate pool of long-listed, liquid, multi-sector common stocks by
# current Massive market capitalization and keeps the top EXP10_UNIVERSE_SIZE_RUN names
# that have full-period price history (see results/RESULTS.md, Deviations from the paper).
EXP10_CANDIDATE_TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "NVDA", "TSLA", "JPM", "V",
    "MA", "UNH", "HD", "PG", "JNJ", "XOM", "CVX", "ABBV", "KO", "PEP",
    "WMT", "MRK", "BAC", "PFE", "COST", "DIS", "CSCO", "ABT", "MCD", "ADBE",
    "CRM", "NFLX", "TMO", "ACN", "LIN", "DHR", "NKE", "TXN", "NEE", "PM",
    "UNP", "LOW", "ORCL", "HON", "UPS", "QCOM", "IBM", "AMGN", "CAT", "GE",
    "BA", "SBUX", "MDT", "GS", "BLK", "AXP", "LMT", "INTU", "DE", "SPGI",
    "ISRG", "PLD", "SYK", "GILD", "ADP", "MMC", "CB", "AMT", "NOW", "MO",
    "TJX", "ZTS", "BKNG", "MDLZ", "CI", "SO", "DUK", "SCHW", "CME", "USB",
    "PNC", "TGT", "CL", "ITW", "APD", "EMR", "FDX", "ETN", "NSC", "ECL",
    "AON", "MCO", "PGR", "AIG", "MET", "PSA", "WM", "SHW", "F", "GM",
]  # 100 candidates; source: public large-cap constituents, long trading history before 2010
