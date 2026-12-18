#!/bin/bash
# Better variant: more training data. Adds F_denser-selected pixels from the
# *training* DSIs only (t <= 15.5 s; test frames untouched) to the reference
# training set, and trains 6 epochs with cosine LR decay. Same model size.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
ensure_denser_data
bash "$HERE/../lib/run_variant.sh" "$HERE" "--extra-train $RT_DATA/denser/train.npz --epochs 6 --cosine"
