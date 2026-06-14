#!/bin/bash
# Compute-node job: smoke-test the DERD-Net reproduction end to end.

set -euo pipefail
cd /home/user

rm -rf data/synthetic_dsi checkpoints/derdnet checkpoints/argmax scoring/scores.json

python data/synthetic_dsi.py --output-dir data/synthetic_dsi --train 6000 --val 1000 --test 2000
DATA_DIR=data/synthetic_dsi bash scripts/baseline.sh
DATA_DIR=data/synthetic_dsi EPOCHS=3 BATCH_SIZE=64 bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
