#!/bin/bash
# Self-contained evaluator. It reads prediction artifacts and writes scores.json.

set -euo pipefail
cd /home/user

python -m eval.evaluate_predictions \
  --derdnet-dir "${DERDNET_DIR:-checkpoints/mvsec_flying1_subdsi/derdnet}" \
  --argmax-dir "${ARGMAX_DIR:-checkpoints/mvsec_flying1_subdsi/argmax}" \
  --output scoring/scores.json \
  "$@"
