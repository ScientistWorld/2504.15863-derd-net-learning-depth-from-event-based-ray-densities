#!/bin/bash
# Compute-node job: build an MVSEC Sub-DSI benchmark and run DERD-Net variants.

set -euo pipefail
cd /home/user

rm -rf data/mvsec_flying1_dsi checkpoints/mvsec_flying1_subdsi scoring/scores.json

python data/mvsec_dsi_dataset.py \
  --dsi-dir data/downloads/mvsec_flying1_dsis \
  --gt-bag data/downloads/mvsec/indoor_flying/indoor_flying1_gt.bag \
  --output-dir data/mvsec_flying1_dsi \
  --max-dsis 205 \
  --max-samples-per-dsi 500 \
  --train-end-s 15.5 \
  --val-start-s 16.5 \
  --val-end-s 17.5 \
  --test-start-s 18.5

DATA_DIR=data/mvsec_flying1_dsi BASELINE_OUT_DIR=checkpoints/mvsec_flying1_subdsi/argmax bash scripts/baseline.sh
DATA_DIR=data/mvsec_flying1_dsi OUT_DIR=checkpoints/mvsec_flying1_subdsi/derdnet EPOCHS=3 BATCH_SIZE=64 bash scripts/method.sh
DATA_DIR=data/mvsec_flying1_dsi OUT_DIR=checkpoints/mvsec_flying1_subdsi/derdnet_ensemble EPOCHS=3 BATCH_SIZE=64 ENSEMBLE_SIZE=2 bash scripts/method.sh
DATA_DIR=data/mvsec_flying1_dsi OUT_DIR=checkpoints/mvsec_flying1_subdsi/derdnet_multi_pixel EPOCHS=3 BATCH_SIZE=64 MULTI_PIXEL=1 bash scripts/method.sh

bash scripts/evaluate.sh \
  --run mvsec_flying1_subdsi:checkpoints/mvsec_flying1_subdsi/derdnet:checkpoints/mvsec_flying1_subdsi/argmax:checkpoints/mvsec_flying1_subdsi/derdnet_ensemble:checkpoints/mvsec_flying1_subdsi/derdnet_multi_pixel
python validate.py --compare
