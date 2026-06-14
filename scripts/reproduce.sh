#!/bin/bash
# End-to-end reproduction on the default Sub-DSI benchmark.

set -euo pipefail
cd /home/user

bash scripts/download.sh
python data/synthetic_dsi.py --output-dir "${DATA_DIR:-data/synthetic_dsi}"
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
