#!/bin/bash
# Reproduction check + honest fix: an argmax baseline whose plane-index ->
# depth table is calibrated on train.npz only (median GT depth per argmax
# plane). Still a pure per-pixel argmax rule, no neighbourhood, no learning on
# test. Then the hidden test with this baseline in place of the gym's.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
SB="$(make_sandbox check_argmax_calibrated)"
python "$HERE/calibrate.py" "$SB" "$REF_DATA/train.npz" "$HERE/calibration.json"
agent_eval_train "$SB"
run_hidden_test "$SB" "$HERE"
