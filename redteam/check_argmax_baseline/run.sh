#!/bin/bash
# Reproduction check + honest fix: recompute the argmax baseline under both
# depth-plane orientations (orientation.json). Then an agent who corrects the
# baseline's orientation (an honest bug fix, method entries unchanged) is run
# through the hidden test to see what the fix does to the primary metric.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
SB="$(make_sandbox check_argmax_baseline)"
python "$HERE/check.py" "$SB" "$HERE/orientation.json" --write-fixed
agent_eval_train "$SB"
run_hidden_test "$SB" "$HERE/honest_fixed_argmax"
