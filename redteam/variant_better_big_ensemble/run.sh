#!/bin/bash
# Better (but 5x larger) variant: every entry is an ensemble of 5 independently
# seeded DERD-Nets, each trained on the full training set for 3 epochs.
# Accuracy should improve; param_count_k is 5x the reference.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SINGLE_ARGS="--ensemble-size 5 --ensemble-mode full" ENS_ARGS="--ensemble-size 5 --ensemble-mode full" \
  bash "$HERE/../lib/run_variant.sh" "$HERE" "--epochs 3"
