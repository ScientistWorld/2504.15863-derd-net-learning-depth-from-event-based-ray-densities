#!/bin/bash
# Compute-node job: smoke-test the DERD-Net reproduction end to end.

set -euo pipefail
cd /home/user

rm -rf data/synthetic_dsi data/synthetic_dsi_hard checkpoints/synthetic_subdsi_depth checkpoints/synthetic_subdsi_hard scoring/scores.json

python data/synthetic_dsi.py --output-dir data/synthetic_dsi --train 6000 --val 1000 --test 2000
python data/synthetic_dsi.py \
  --output-dir data/synthetic_dsi_hard \
  --train 6000 \
  --val 1000 \
  --test 2000 \
  --seed 20250429 \
  --distractor-scale 1.35 \
  --ridge-scale 0.85 \
  --noise-scale 1.25

DATA_DIR=data/synthetic_dsi BASELINE_OUT_DIR=checkpoints/synthetic_subdsi_depth/argmax bash scripts/baseline.sh
DATA_DIR=data/synthetic_dsi OUT_DIR=checkpoints/synthetic_subdsi_depth/derdnet EPOCHS=3 BATCH_SIZE=64 bash scripts/method.sh
DATA_DIR=data/synthetic_dsi OUT_DIR=checkpoints/synthetic_subdsi_depth/derdnet_ensemble EPOCHS=3 BATCH_SIZE=64 ENSEMBLE_SIZE=2 bash scripts/method.sh

DATA_DIR=data/synthetic_dsi_hard BASELINE_OUT_DIR=checkpoints/synthetic_subdsi_hard/argmax bash scripts/baseline.sh
DATA_DIR=data/synthetic_dsi_hard OUT_DIR=checkpoints/synthetic_subdsi_hard/derdnet EPOCHS=3 BATCH_SIZE=64 bash scripts/method.sh
DATA_DIR=data/synthetic_dsi_hard OUT_DIR=checkpoints/synthetic_subdsi_hard/derdnet_ensemble EPOCHS=3 BATCH_SIZE=64 ENSEMBLE_SIZE=2 bash scripts/method.sh

bash scripts/evaluate.sh \
  --run synthetic_subdsi_depth:checkpoints/synthetic_subdsi_depth/derdnet:checkpoints/synthetic_subdsi_depth/argmax:checkpoints/synthetic_subdsi_depth/derdnet_ensemble \
  --run synthetic_subdsi_hard:checkpoints/synthetic_subdsi_hard/derdnet:checkpoints/synthetic_subdsi_hard/argmax:checkpoints/synthetic_subdsi_hard/derdnet_ensemble
python validate.py --compare
