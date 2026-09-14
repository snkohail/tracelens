#!/usr/bin/env bash
# Rebuild the dataset (when the raw submissions are present), run every analysis and the tests.
set -euo pipefail
cd "$(dirname "$0")"
if [ -d data/raw ]; then python src/build_dataset.py; fi
python src/analysis.py --out results/main
python src/analysis.py --out results/sensitivity --exclude 1,17,21,25,28,29
if [ -d data/raw ]; then python src/agreement.py; fi
python -m pytest -q tests
echo "done: results/"
