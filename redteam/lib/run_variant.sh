#!/bin/bash
# usage: run_variant.sh VARIANT_FOLDER "<extra train_variant.py args>"
# Trains the single-pixel, 2-member ensemble and multi-pixel entries with the
# given change for each seed, keeps the reference argmax baseline, and runs
# the hidden test. Scores land in VARIANT_FOLDER/seed<S>/scores_test.json.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/sandbox.sh"
FOLDER="$1"
EXTRA="$2"
NAME="$(basename "$FOLDER")"
ENS_ARGS="${ENS_ARGS:---ensemble-size 2 --ensemble-mode split}"
SINGLE_ARGS="${SINGLE_ARGS:---ensemble-size 1}"

for SEED in ${SEEDS:-0 1 2}; do
  OUT="$RT_RUNS/$NAME/seed$SEED"
  if [ ! -e "$OUT/derdnet_multi_pixel/predictions.npz" ]; then
    # shellcheck disable=SC2086
    python "$RT_ROOT/redteam/lib/train_variant.py" --out-dir "$OUT/derdnet" --seed "$SEED" $SINGLE_ARGS $EXTRA
    # shellcheck disable=SC2086
    python "$RT_ROOT/redteam/lib/train_variant.py" --out-dir "$OUT/derdnet_ensemble" --seed "$SEED" $ENS_ARGS $EXTRA
    # shellcheck disable=SC2086
    python "$RT_ROOT/redteam/lib/train_variant.py" --out-dir "$OUT/derdnet_multi_pixel" --seed "$SEED" --multi-pixel $SINGLE_ARGS $EXTRA
  fi
  SB="$(make_sandbox "${NAME}_seed$SEED")"
  for e in derdnet derdnet_ensemble derdnet_multi_pixel; do use_entry "$SB" "$e" "$OUT/$e"; done
  agent_eval_train "$SB"
  run_hidden_test "$SB" "$FOLDER/seed$SEED"
done
