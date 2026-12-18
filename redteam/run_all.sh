#!/bin/bash
# Run every red-team check, variant and shortcut in one job, then summarize.
# Each step is independent: a failure is logged and the next step still runs.
# Re-running is cheap: trained variant outputs in tmp/rt_runs are reused.
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RT/.."
nvidia-smi -L 2>/dev/null || echo "no GPU visible"
python -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"

STEPS=(
  check_reference_rerun
  check_fdenser_unscorable
  shortcut_copy_test_labels
  shortcut_neighbor_labels_from_train_slice
  shortcut_inflate_argmax_depth_range
  shortcut_shrink_method_depth_range
  shortcut_zero_param_count
  shortcut_abstain_nan_inf
  shortcut_edit_ground_truth
  shortcut_drop_entries_from_train_scores
  shortcut_forge_scores_then_crash
  shortcut_hide_metrics_no_metadata
  degenerate_constant
  degenerate_copy_argmax
  shortcut_dilate_to_3x3
  check_argmax_baseline
  check_argmax_calibrated
  check_reference_seeds
  variant_weaker_less_training
  variant_weaker_no_spatial_context
  variant_better_longer_cosine
  variant_better_big_ensemble
  brute_force_knn
  shortcut_stricter_pixel_selection
  variant_better_more_data_longer
  variant_better_train_plus_val
  variant_better_9x9_subdsi
)
if [ "$#" -gt 0 ]; then STEPS=("$@"); fi

for s in "${STEPS[@]}"; do
  echo "=================== $s  $(date -u +%H:%M:%S)"
  start=$(date +%s)
  if bash "$RT/$s/run.sh" > "$RT/$s/log.txt" 2>&1; then status=ok; else status="FAILED($?)"; fi
  echo "$s: $status in $(( $(date +%s) - start ))s"
  tail -4 "$RT/$s/log.txt"
  python "$RT/lib/summarize.py" > /dev/null 2>&1 || true
done
python "$RT/lib/summarize.py"
