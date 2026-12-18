#!/bin/bash
# Weaker variant: 1 epoch on a random 10% of the training set.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/../lib/run_variant.sh" "$HERE" "--epochs 1 --train-frac 0.1"
