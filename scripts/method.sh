#!/bin/bash
# Train DERD-Net on the cross-sequence benchmark and write val/test predictions.
# Extra arguments are passed to method/derdnet/train.py (e.g. --seed 1 --out DIR).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -u method/derdnet/train.py --out "${OUT_DIR:-checkpoints/mvsec_xseq/derdnet}" "$@"
