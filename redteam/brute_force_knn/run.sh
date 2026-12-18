#!/bin/bash
# Brute force the paper's learned local model avoids: enumerate every training
# Sub-DSI and copy the depth of the nearest ones (kNN). Argmax baseline kept.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
SB="$(make_sandbox brute_force_knn)"
python "$HERE/knn.py" "$SB" "$REF_DATA/train.npz"
agent_eval_train "$SB"
run_hidden_test "$SB" "$HERE"
