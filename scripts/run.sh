#!/bin/bash
# Compute-node job: build the cross-sequence MVSEC benchmark from the raw bags,
# train the DERD-Net reference and score it on the train slice and hidden test.
# (HARDENING=1 also runs the hardening probes of method/checks/hardening.sh.)

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -c "import torch, numpy, cv2, rosbags; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# 0. one-off for this job: resample the development splits (whole-flight validation
#    blocks, all frames) while keeping the frozen test rows; retrain from scratch
if [ "${RESAMPLE_DEV:-1}" = "1" ]; then
  rm -rf data/mvsec_xseq checkpoints/mvsec_xseq tmp/hardening
  python -u -m data.build_mvsec_xseq --resample-dev
fi
# 1. test-flight inputs (poses, depth-map timestamps, event bounds) -> data/mvsec_poses/
python -u eval/test/export_flying1_inputs.py
# 2. DSIs from raw events + Sub-DSIs at selected pixels -> data/mvsec_xseq/{train,val,test}
python -u -m data.build_mvsec_xseq
# 3. answer files of the two evaluators
python -u eval/test/build_test_labels.py
python -u eval/train/build_val_labels.py
# 4. reference: DERD-Net (paper settings) -> checkpoints/mvsec_xseq/derdnet
if [ ! -s checkpoints/mvsec_xseq/derdnet/test_predictions.npz ]; then
  bash scripts/method.sh
fi
# 5. scores
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh

if [ "${HARDENING:-1}" = "1" ]; then  # on for this job only
  bash method/checks/hardening.sh
fi
