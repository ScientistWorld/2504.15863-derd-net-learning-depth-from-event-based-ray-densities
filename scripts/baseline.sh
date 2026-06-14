#!/bin/bash
# Run the MC-EMVS-style argmax baseline on the same Sub-DSI test split.

set -euo pipefail
cd /home/user

DATA_DIR="${DATA_DIR:-data/synthetic_dsi}"
OUT_DIR="${BASELINE_OUT_DIR:-checkpoints/argmax}"

if [ ! -e "$DATA_DIR/test.npz" ]; then
  python data/synthetic_dsi.py --output-dir "$DATA_DIR"
fi

python -m baseline.argmax.run_argmax --data-dir "$DATA_DIR" --output-dir "$OUT_DIR"
