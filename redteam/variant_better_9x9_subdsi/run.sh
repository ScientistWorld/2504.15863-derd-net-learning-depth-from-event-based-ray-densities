#!/bin/bash
# Better variant backed by the paper (Appendix Tab. 6: 9x9 Sub-DSIs reduce
# MAE ~5% vs 7x7): same rows, labels, schedule (3 epochs) and architecture,
# input window radius 4 instead of 3 (GRU width 196 -> ~270k params, which
# the param_count_k constraint should charge for).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
if [ ! -e "$RT_DATA/sub9/test.npz" ]; then python "$HERE/build_9x9.py" "$RT_DATA/sub9"; fi
bash "$HERE/../lib/run_variant.sh" "$HERE" "--data-dir $RT_DATA/sub9 --test-npz $RT_DATA/sub9/test.npz --radius 4 --epochs 3"
