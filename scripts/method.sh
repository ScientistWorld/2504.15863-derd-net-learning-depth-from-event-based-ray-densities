#!/bin/bash
# Train and run DERD-Net on the configured Sub-DSI benchmark.

set -euo pipefail
cd /home/user

DATA_DIR="${DATA_DIR:-data/synthetic_dsi}"
OUT_DIR="${OUT_DIR:-checkpoints/derdnet}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-64}"
ENSEMBLE_SIZE="${ENSEMBLE_SIZE:-1}"

if [ ! -e "$DATA_DIR/train.npz" ]; then
  python data/synthetic_dsi.py --output-dir "$DATA_DIR"
fi

python -m method.derdnet.train \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --ensemble-size "$ENSEMBLE_SIZE"
