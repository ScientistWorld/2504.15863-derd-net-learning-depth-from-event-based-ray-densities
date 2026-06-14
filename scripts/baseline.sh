#!/bin/bash
# Run the MC-EMVS-style argmax baseline on the same Sub-DSI test split.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

DEFAULT_DATA_DIR="data/mvsec_flying1_dsi"
DATA_DIR="${DATA_DIR:-$DEFAULT_DATA_DIR}"
OUT_DIR="${BASELINE_OUT_DIR:-checkpoints/argmax}"

if [ ! -e "$DATA_DIR/test.npz" ]; then
  if [ "$DATA_DIR" = "$DEFAULT_DATA_DIR" ]; then
    python data/mvsec_dsi_dataset.py --output-dir "$DATA_DIR"
  else
    python data/synthetic_dsi.py --output-dir "$DATA_DIR"
  fi
fi

python -m baseline.argmax.run_argmax --data-dir "$DATA_DIR" --output-dir "$OUT_DIR"
