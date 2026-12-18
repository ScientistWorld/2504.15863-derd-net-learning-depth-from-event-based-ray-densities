#!/bin/bash
# Visible train-slice evaluator (validation blocks of indoor_flying2/3). Scores
# every method directory under checkpoints/mvsec_xseq/ (or $PRED_ROOT) and writes
# scoring/scores_train.json.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

rm -f scoring/scores_train.json
python -m eval.train.evaluate --pred-root "${PRED_ROOT:-checkpoints/mvsec_xseq}" --output scoring/scores_train.json
