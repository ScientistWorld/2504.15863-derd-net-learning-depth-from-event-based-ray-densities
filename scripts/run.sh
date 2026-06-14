#!/bin/bash
# Compute-node job: score the frozen final artifacts on visible train and held-out test slices.

set -euo pipefail
cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
