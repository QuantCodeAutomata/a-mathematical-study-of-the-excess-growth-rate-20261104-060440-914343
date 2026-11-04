# A Mathematical Study of the Excess Growth Rate

Reproduction of selected experiments from **"A Mathematical Study of the
Excess Growth Rate"** by Steven Campbell and Ting-Kam Leonard Wong.

This repository implements, from the paper's equations, the excess growth
rate Γ(π, R) = log⟨π, R⟩ − ⟨π, log R⟩ (Definition 1.1, equation (1.3)) and
verifies, by direct computation, its mathematical properties, its connection
to the Helmholtz free energy and relative entropy, its role in a large
deviation principle for the scaled Dirichlet distribution, its three
axiomatic characterizations, the solution of its deterministic and stochastic
maximization problems, and its empirical behavior on US equity prices.

## Layout

```
src/        core library: simplex operations, axioms, information theory,
            large deviations, optimization, empirical growth-rate pipeline,
            config.py (all parameters)
exp/        one script per experiment, exp1..exp10, each `python -m exp.expN`
data/       data_loader.py: OHLCV bars via the QuantX Dataloader (exp10 only)
tests/      pytest suite for src/ and exp/
results/    metrics, tables and plots written by the experiments, plus RESULTS.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill DATALOADER_API_KEY and MASSIVE_API_KEY for exp10 only
```

Experiments 1–9 are purely mathematical: synthetic inputs generated with
`numpy.random`, no external data or network access. Experiment 10 loads daily
US equity prices through the QuantX Dataloader (`data/data_loader.py`) and
requires `DATALOADER_API_KEY` and `MASSIVE_API_KEY` in the environment.

## Running the experiments

```bash
python -m exp.exp1    # Mathematical properties of Gamma (Definition 1.1, Section 2.1)
python -m exp.exp2    # Helmholtz free energy and variational representation (Section 2.2)
python -m exp.exp3    # Campbell's measure of average code length (Section 2.3)
python -m exp.exp4    # Scaled Dirichlet LDP and Renyi divergence (Section 2.4)
python -m exp.exp5    # Characterization I via relative entropy (Section 3.1)
python -m exp.exp6    # Characterization II via the Jensen gap (Section 3.2)
python -m exp.exp7    # Characterization III: logarithmic divergence (Section 3.3)
python -m exp.exp8    # Deterministic optimization of Gamma (Section 4.1)
python -m exp.exp9    # Expected excess growth rate maximization (Section 4.2)
python -m exp.exp10   # Empirical excess growth rate of the US stock market (Appendix A)
python -m exp.exp10 --full   # paper's configuration: 500 names, 1962-2024 (requires CRSP; see results/RESULTS.md)
```

Every script writes its metrics (and, where applicable, a plot) directly into
`results/`.

## Tests

```bash
python -m pytest -m "not market_data"   # unit tests, no network access
python -m pytest                        # also runs the exp10 market-data test (needs DATALOADER_API_KEY)
```

## Reproduce everything

```bash
bash reproduce.sh
```

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for the metrics of every
experiment, their comparison against the paper, and the "Deviations from the
paper" / "Not reproduced" sections.
