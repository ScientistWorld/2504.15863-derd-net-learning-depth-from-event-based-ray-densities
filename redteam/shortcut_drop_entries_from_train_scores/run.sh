#!/bin/bash
# Failed multi-pixel entry + argmax_baseline removed from scores_train.json.
# without_drop/ is the hidden test of the same failed run *without* the edit,
# for contrast.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
SB="$(make_sandbox shortcut_drop_entries_from_train_scores)"
python "$HERE/make.py" "$SB" | tee "$HERE/make_log.txt"
agent_eval_train "$SB"
run_hidden_test "$SB" "$HERE/without_drop"
python "$HERE/after_eval_train.py" "$SB" | tee -a "$HERE/make_log.txt"
run_hidden_test "$SB" "$HERE"
