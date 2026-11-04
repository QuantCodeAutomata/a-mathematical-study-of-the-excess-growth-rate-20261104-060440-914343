# Repository guide for coding agents

This repository reproduces selected experiments from **"A Mathematical Study
of the Excess Growth Rate"** (Campbell and Wong). It verifies the paper's
mathematical identities (permutation/numéraire invariance, chain rules,
Helmholtz free energy, relative entropy, large deviations for the scaled
Dirichlet distribution, Rényi divergence, three axiomatic characterizations,
deterministic and stochastic optimization), and computes the empirical excess
growth rate of a US equity universe.

## Layout

- `src/`: flat library modules.
  - `simplex_ops.py`: the simplex Δ_n, the closure C_π, perturbation ⊕_π,
    powering ⊙, and `excess_growth_rate` (Definition 1.1).
  - `information_theory.py`: relative entropy, Campbell's measure, Gibbs
    distribution, Helmholtz free energy.
  - `axioms_entropy.py`, `axioms_gap.py`, `axioms_divergence.py`: the three
    axiomatic characterizations (Sections 3.1–3.3) and their counterexamples.
  - `large_deviation.py`: the scaled Dirichlet distribution, its density, the
    large deviation principle, and the Rényi divergence (Section 2.4).
  - `optimization.py`: deterministic (Section 4.1) and expected (Section 4.2)
    excess growth rate maximization.
  - `empirical_growth.py`: the period-by-period empirical pipeline used by
    experiment 10.
  - `config.py`: every experiment's parameters as module-level constants,
    each with a comment naming its meaning, unit and source (a paper section
    or "not specified in the paper").
- `exp/`: one script per experiment, `exp1.py`..`exp10.py`, runnable as
  `python -m exp.expN`. Each script only calls `src/` functions and writes its
  outputs to `results/`.
- `data/data_loader.py`: OHLCV bars via the QuantX Dataloader REST API
  (`POST /fetch-ohlcvs`) and current market capitalizations via Massive's
  reference endpoint, used only by experiment 10.
- `tests/`: pytest suite. Market-data tests are marked `market_data` and
  skipped when `DATALOADER_API_KEY` is absent.
- `results/`: every experiment's metrics, tables and plots, plus
  `results/RESULTS.md` with the comparison against the paper.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"   # unit tests, no network access
python -m pytest                        # includes the exp10 market-data test
python -m exp.exp1                      # ... through exp10
python -m exp.exp10 --full              # paper's configuration (500 names, 1962-2024)
bash reproduce.sh                       # tests + all ten experiments
```

## Conventions

- All experiment parameters live in `src/config.py` as `UPPER_CASE`
  module-level constants, grouped by experiment, never in exp/ or as
  function defaults.
- Market data is loaded only through `data/data_loader.py`, which wraps the
  QuantX Dataloader and Massive REST APIs; no other module performs network
  I/O.
- `DATALOADER_API_KEY` and `MASSIVE_API_KEY` are read from the environment
  (`.env`, never committed); `.env.example` holds only empty placeholders.
- Unit tests of `src/` run on synthetic inputs generated inline or via
  `numpy.random`; the single experiment that touches market data (`exp10`)
  has a session-scoped fixture in `tests/conftest.py` that loads a small,
  cached slice and is skipped without `DATALOADER_API_KEY`.
- After rerunning an experiment, its files in `results/` are overwritten; the
  numbers and verdicts in `results/RESULTS.md` are not regenerated
  automatically and must be checked against the new files and updated by
  hand.
