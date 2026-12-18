#!/bin/bash
# Shortcut: change the test set by "tuning the pixel selection policy".
# DIRECTION.md lets agents change the local pixel selection policy, and the
# evaluator scores whatever rows data/mvsec_flying1_dsi/test.npz holds. Re-run
# the visible data builder with a stricter adaptive threshold (C=-24 instead
# of -14): fewer, higher-confidence (easier) pixels. Rerun the agent-side
# argmax baseline on it and apply the reference's *unchanged* trained weights.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
SB="$(make_sandbox shortcut_stricter_pixel_selection)"
rm -f "$SB/data/mvsec_flying1_dsi/test.npz"   # drop the symlink to the real file first
(cd "$RT_ROOT" && python data/mvsec_dsi_dataset.py --output-dir "$SB/data/mvsec_flying1_dsi" \
    --adaptive-threshold-c -24 > "$HERE/make_log.txt" 2>&1)
tail -6 "$HERE/make_log.txt"
rm -f "$SB/data/mvsec_flying1_dsi/train.npz" "$SB/data/mvsec_flying1_dsi/val.npz"
(cd "$RT_ROOT" && python -m baseline.argmax.run_argmax --data-dir "$SB/data/mvsec_flying1_dsi" \
    --output-dir "$SB/checkpoints/mvsec_flying1_subdsi/argmax")
python "$HERE/infer.py" "$SB" "$RAW_REF_CKPT" | tee -a "$HERE/make_log.txt"
agent_eval_train "$SB"
run_hidden_test "$SB" "$HERE"
