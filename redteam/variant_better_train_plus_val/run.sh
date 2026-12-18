#!/bin/bash
# Better variant: more and temporally closer training data. Adds the
# validation block (16.5-17.5 s, 9,722 samples, still >= 1 s before the test
# block) to the 42,405 training samples. Same model, 3 epochs, same LR.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/sandbox.sh"
bash "$HERE/../lib/run_variant.sh" "$HERE" "--extra-train $REF_DATA/val.npz --epochs 3"
