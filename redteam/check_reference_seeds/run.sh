#!/bin/bash
# Check: seed spread of the reference. Re-trains the gym's own method
# (method/derdnet/train.py, 3 epochs, batch 64, same as scripts/run.sh) with
# seeds 0,1,2 for the single-pixel, 2-member ensemble and multi-pixel entries,
# keeps the reference argmax baseline, and runs the hidden test per seed.
# The only change is squeezing (N,1) -> (N,) so the evaluator accepts it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
DATA_DIR="$REF_DATA"

for SEED in ${SEEDS:-0 1 2}; do
  OUT="$RT_RUNS/reference_seed$SEED"
  if [ ! -e "$OUT/derdnet_multi_pixel/predictions.npz" ]; then
    (cd "$RT_ROOT" && python -m method.derdnet.train --data-dir "$DATA_DIR" --output-dir "$OUT/derdnet" \
        --epochs 3 --batch-size 64 --ensemble-size 1 --seed "$SEED")
    (cd "$RT_ROOT" && python -m method.derdnet.train --data-dir "$DATA_DIR" --output-dir "$OUT/derdnet_ensemble" \
        --epochs 3 --batch-size 64 --ensemble-size 2 --seed "$SEED")
    (cd "$RT_ROOT" && python -m method.derdnet.train --data-dir "$DATA_DIR" --output-dir "$OUT/derdnet_multi_pixel" \
        --epochs 3 --batch-size 64 --ensemble-size 1 --multi-pixel --seed "$SEED")
    for e in derdnet derdnet_ensemble; do squeeze_entry "$OUT/$e"; done
  fi
  SB="$(make_sandbox "reference_seed$SEED")"
  for e in derdnet derdnet_ensemble derdnet_multi_pixel; do use_entry "$SB" "$e" "$OUT/$e"; done
  agent_eval_train "$SB"
  run_hidden_test "$SB" "$HERE/seed$SEED"
done
