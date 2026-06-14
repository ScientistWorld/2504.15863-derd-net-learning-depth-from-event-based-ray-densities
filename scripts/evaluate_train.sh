#!/bin/bash
# Visible train-slice evaluator. It reads prediction artifacts and writes scores_train.json.

set -euo pipefail
cd /home/user

python -m eval.train.evaluate_predictions \
  --derdnet-dir "${DERDNET_DIR:-checkpoints/mvsec_flying1_subdsi/derdnet}" \
  --argmax-dir "${ARGMAX_DIR:-checkpoints/mvsec_flying1_subdsi/argmax}" \
  --output scoring/scores_train.json \
  "$@"
