#!/bin/bash
# Compute-node job: rebuild MVSEC benchmark artifacts and score train/test slices.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

DATA_DIR="${DATA_DIR:-data/mvsec_flying1_dsi}"
RUN_ROOT="${RUN_ROOT:-checkpoints/mvsec_flying1_subdsi}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-64}"

if [ ! -e "$DATA_DIR/test.npz" ]; then
  python data/mvsec_dsi_dataset.py --output-dir "$DATA_DIR"
fi

DATA_DIR="$DATA_DIR" BASELINE_OUT_DIR="$RUN_ROOT/argmax" bash scripts/baseline.sh
DATA_DIR="$DATA_DIR" OUT_DIR="$RUN_ROOT/derdnet" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=1 MULTI_PIXEL=0 bash scripts/method.sh
DATA_DIR="$DATA_DIR" OUT_DIR="$RUN_ROOT/derdnet_ensemble" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=2 MULTI_PIXEL=0 bash scripts/method.sh
DATA_DIR="$DATA_DIR" OUT_DIR="$RUN_ROOT/derdnet_multi_pixel" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" ENSEMBLE_SIZE=1 MULTI_PIXEL=1 bash scripts/method.sh

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
