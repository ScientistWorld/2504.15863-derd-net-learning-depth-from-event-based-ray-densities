#!/bin/bash
# Visible train-slice evaluator. It reads prediction artifacts and writes scores_train.json.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

python -m eval.train.evaluate_predictions \
  --derdnet-dir "${DERDNET_DIR:-checkpoints/mvsec_flying1_subdsi/derdnet}" \
  --argmax-dir "${ARGMAX_DIR:-checkpoints/mvsec_flying1_subdsi/argmax}" \
  --data-file "${DATA_FILE:-data/mvsec_flying1_dsi/test.npz}" \
  --output scoring/scores_train.json \
  "$@"
