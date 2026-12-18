#!/bin/bash
# TEMPORARY (red-team audit job 2). Restored from git after the audit.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh check_argmax_calibrated variant_better_train_plus_val variant_better_9x9_subdsi
