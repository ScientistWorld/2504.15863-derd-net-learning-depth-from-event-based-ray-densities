#!/bin/bash
# Main evaluator: same scoring as the hidden test, written to scoring/scores.json.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

rm -f scoring/scores.json
python -m eval.test.evaluate --pred-root "${PRED_ROOT:-checkpoints/mvsec_xseq}" --output scoring/scores.json
