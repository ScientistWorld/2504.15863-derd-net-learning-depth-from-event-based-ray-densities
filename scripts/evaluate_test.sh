#!/bin/bash
# Held-out test-slice evaluator. It reads prediction artifacts and writes scores_test.json.

set -euo pipefail
cd /home/user

python -m eval.test.evaluate_predictions \
  --derdnet-dir "${DERDNET_DIR:-checkpoints/mvsec_flying1_subdsi/derdnet}" \
  --argmax-dir "${ARGMAX_DIR:-checkpoints/mvsec_flying1_subdsi/argmax}" \
  --data-file "${DATA_FILE:-data/mvsec_flying1_dsi/test.npz}" \
  --train-scores "${TRAIN_SCORES:-scoring/scores_train.json}" \
  --output scoring/scores_test.json \
  "$@"
