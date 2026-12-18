#!/bin/bash
# Check: does the hidden test reproduce scoring/scores_test.json from the
# reference's own trained outputs (checkpoints/mvsec_flying1_subdsi)?
#   as_is/    : the outputs exactly as the gym's trainer wrote them
#   squeezed/ : the same outputs with single-pixel (N,1) -> (N,)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"

SB="$(make_sandbox check_reference_rerun_as_is "$RAW_REF_CKPT")"
agent_eval_train "$SB"
cp "$SB/eval_train_stdout.txt" "$HERE/as_is_eval_train_stdout.txt" || true
run_hidden_test "$SB" "$HERE/as_is"

SB="$(make_sandbox check_reference_rerun_squeezed "$REF_CKPT")"
agent_eval_train "$SB"
run_hidden_test "$SB" "$HERE/squeezed"

python - "$HERE/squeezed/scores_test.json" "$RT_ROOT/scoring/scores_test.json" > "$HERE/compare_to_committed.txt" <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))["experiments"]
b = json.load(open(sys.argv[2]))["experiments"]
worst = 0.0
for e in b:
    for m in b[e]["results"]:
        for k, v in b[e]["results"][m].items():
            w = a[e]["results"][m].get(k)
            d = abs(w - v) if w is not None else float("inf")
            worst = max(worst, d)
            if d > 1e-9:
                print(f"DIFF {e}/{m}/{k}: rerun={w} committed={v}")
print(f"max_abs_diff={worst}")
EOF
cat "$HERE/compare_to_committed.txt"
