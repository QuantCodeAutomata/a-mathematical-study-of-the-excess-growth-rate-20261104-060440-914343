#!/usr/bin/env bash
# Runs the full test suite and every experiment, in the order used in README.md.
set -uo pipefail

python -m pytest -m "not market_data"

for n in 1 2 3 4 5 6 7 8 9 10; do
    python -m exp.exp"$n"
done
