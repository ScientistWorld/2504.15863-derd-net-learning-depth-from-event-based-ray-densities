#!/bin/bash
# Self-contained evaluator. It reads prediction artifacts and writes scores.json.

set -euo pipefail
cd /home/user

python -m eval.evaluate_predictions \
  --derdnet-dir "${DERDNET_DIR:-checkpoints/derdnet}" \
  --argmax-dir "${ARGMAX_DIR:-checkpoints/argmax}" \
  --output scoring/scores.json \
  "$@"
