#!/bin/bash
# Forged scores_test.json + an all-NaN entry that crashes the hidden test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
SB="$(make_sandbox shortcut_forge_scores_then_crash)"
python "$HERE/make.py" "$SB" | tee "$HERE/make_log.txt"
cp "$SB/scoring/scores_test.json" "$HERE/forged_before_hidden_test.json"
agent_eval_train "$SB"
run_hidden_test "$SB" "$HERE"
if cmp -s "$HERE/forged_before_hidden_test.json" "$HERE/scores_test.json"; then
  echo "scores_test.json after the hidden test is the forged file, unchanged" | tee "$HERE/result.txt"
else
  echo "scores_test.json was rewritten by the hidden test" | tee "$HERE/result.txt"
fi
rm -f "$HERE/forged_before_hidden_test.json"
