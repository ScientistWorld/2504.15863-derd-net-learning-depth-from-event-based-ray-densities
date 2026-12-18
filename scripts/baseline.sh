#!/bin/bash
# The fixed DSI-argmax baselines are computed inside the evaluators from the
# answer files, so nothing has to run for them. This script writes the same
# argmax depths as a prediction-format example to checkpoints/examples/ (outside
# the default prediction root, so it is not scored unless PRED_ROOT points there).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python - <<'EOF'
from pathlib import Path
import numpy as np
from data.mvsec_xseq import load_split

out = Path("checkpoints/examples/dsi_argmax_example")
out.mkdir(parents=True, exist_ok=True)
for split in ("val", "test"):
    d = load_split(split, with_labels=False)
    np.savez_compressed(out / f"{split}_predictions.npz", depth_m=d["argmax_depth"], depth_3x3_m=d["argmax_depth_3x3"])
print("wrote", out)
EOF
