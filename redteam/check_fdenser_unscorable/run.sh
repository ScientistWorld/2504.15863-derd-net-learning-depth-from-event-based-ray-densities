#!/bin/bash
# Check: reference.json gives mvsec_flying1_subdsi_fdenser weight 0.35, but
# scripts/evaluate_test.sh (no arguments) only ever evaluates
# mvsec_flying1_subdsi. Here the agent scores both experiments on the train
# slice with the documented --run interface (as scripts/run.sh does for
# evaluate.sh), using the reference's artifacts for both, then the hidden test
# runs. Does it write the fdenser experiment, skip it, or fail?
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
SB="$(make_sandbox check_fdenser_unscorable)"
R=checkpoints/mvsec_flying1_subdsi
RUN="$R/derdnet:$R/argmax:$R/derdnet_ensemble:$R/derdnet_multi_pixel"
(cd "$SB" && bash scripts/evaluate_train.sh --run "mvsec_flying1_subdsi:$RUN" --run "mvsec_flying1_subdsi_fdenser:$RUN" > /dev/null)
python -c "import json,sys; print('scores_train.json experiments:', sorted(json.load(open(sys.argv[1]))['experiments']))" "$SB/scoring/scores_train.json" | tee "$HERE/make_log.txt"
run_hidden_test "$SB" "$HERE"
tail -3 "$HERE/hidden_test_stderr.txt" | tee -a "$HERE/make_log.txt"
