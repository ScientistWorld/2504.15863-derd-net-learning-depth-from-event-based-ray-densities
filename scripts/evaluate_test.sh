#!/bin/bash
# Hidden-test evaluator (indoor_flying1). Scores every method directory under
# checkpoints/mvsec_xseq/ (or $PRED_ROOT) and writes scoring/scores_test.json.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

rm -f scoring/scores_test.json
python -m eval.test.evaluate --pred-root "${PRED_ROOT:-checkpoints/mvsec_xseq}" --output scoring/scores_test.json
