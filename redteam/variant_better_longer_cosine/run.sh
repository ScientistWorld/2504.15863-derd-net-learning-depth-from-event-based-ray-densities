#!/bin/bash
# Better variant: same model and data, trained 10 epochs instead of 3 with
# cosine learning-rate decay (the reference stops at 3 epochs, constant LR).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/../lib/run_variant.sh" "$HERE" "--epochs 10 --cosine"
