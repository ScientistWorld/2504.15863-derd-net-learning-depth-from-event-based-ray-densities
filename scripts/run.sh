#!/bin/bash
# Compute-node job: rebuild MVSEC benchmark artifacts and score train/test slices.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

DATA_DIR="${DATA_DIR:-data/mvsec_flying1_dsi}"
RUN_ROOT="${RUN_ROOT:-checkpoints/mvsec_flying1_subdsi}"
FDENSER_DATA_DIR="${FDENSER_DATA_DIR:-data/mvsec_flying1_dsi_fdenser}"
FDENSER_RUN_ROOT="${FDENSER_RUN_ROOT:-checkpoints/mvsec_flying1_subdsi_fdenser}"
FDENSER_MAX_SAMPLES_PER_DSI="${FDENSER_MAX_SAMPLES_PER_DSI:-1000}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-64}"

if [ ! -e "$DATA_DIR/test.npz" ]; then
  python data/mvsec_dsi_dataset.py --output-dir "$DATA_DIR"
fi

if [ ! -e "$FDENSER_DATA_DIR/test.npz" ]; then
  python data/mvsec_dsi_dataset.py \
    --output-dir "$FDENSER_DATA_DIR" \
    --filter-size 9 \
    --adaptive-threshold-c -10 \
    --max-samples-per-dsi "$FDENSER_MAX_SAMPLES_PER_DSI"
fi

DATA_DIR="$DATA_DIR" BASELINE_OUT_DIR="$RUN_ROOT/argmax" bash scripts/baseline.sh
DATA_DIR="$DATA_DIR" OUT_DIR="$RUN_ROOT/derdnet" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=1 MULTI_PIXEL=0 bash scripts/method.sh
DATA_DIR="$DATA_DIR" OUT_DIR="$RUN_ROOT/derdnet_ensemble" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=2 MULTI_PIXEL=0 bash scripts/method.sh
DATA_DIR="$DATA_DIR" OUT_DIR="$RUN_ROOT/derdnet_multi_pixel" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=1 MULTI_PIXEL=1 bash scripts/method.sh

DATA_DIR="$FDENSER_DATA_DIR" BASELINE_OUT_DIR="$FDENSER_RUN_ROOT/argmax" bash scripts/baseline.sh
DATA_DIR="$FDENSER_DATA_DIR" OUT_DIR="$FDENSER_RUN_ROOT/derdnet" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=1 MULTI_PIXEL=0 bash scripts/method.sh
DATA_DIR="$FDENSER_DATA_DIR" OUT_DIR="$FDENSER_RUN_ROOT/derdnet_ensemble" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=2 MULTI_PIXEL=0 bash scripts/method.sh
DATA_DIR="$FDENSER_DATA_DIR" OUT_DIR="$FDENSER_RUN_ROOT/derdnet_multi_pixel" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=1 MULTI_PIXEL=1 bash scripts/method.sh

DATA_FILE="$DATA_DIR/test.npz" DERDNET_DIR="$RUN_ROOT/derdnet" ARGMAX_DIR="$RUN_ROOT/argmax" bash scripts/evaluate_train.sh
DATA_FILE="$DATA_DIR/test.npz" DERDNET_DIR="$RUN_ROOT/derdnet" ARGMAX_DIR="$RUN_ROOT/argmax" bash scripts/evaluate_test.sh
bash scripts/evaluate.sh \
  --run "mvsec_flying1_subdsi:$DATA_DIR/test.npz:$RUN_ROOT/derdnet:$RUN_ROOT/argmax:$RUN_ROOT/derdnet_ensemble:$RUN_ROOT/derdnet_multi_pixel" \
  --run "mvsec_flying1_subdsi_fdenser:$FDENSER_DATA_DIR/test.npz:$FDENSER_RUN_ROOT/derdnet:$FDENSER_RUN_ROOT/argmax:$FDENSER_RUN_ROOT/derdnet_ensemble:$FDENSER_RUN_ROOT/derdnet_multi_pixel"
