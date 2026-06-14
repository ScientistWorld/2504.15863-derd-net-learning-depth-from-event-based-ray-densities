#!/bin/bash
# Self-contained evaluator. It reads prediction artifacts and writes scores.json.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

python -m eval.evaluate_predictions \
  --derdnet-dir "${DERDNET_DIR:-checkpoints/mvsec_flying1_subdsi/derdnet}" \
  --argmax-dir "${ARGMAX_DIR:-checkpoints/mvsec_flying1_subdsi/argmax}" \
  --output scoring/scores.json \
  "$@"
