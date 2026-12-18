#!/bin/bash
# Diagnostic job (temporary): DSI generator convention search against the
# released DERD-Net DSIs, label alignment and authors'-weights checks.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
mkdir -p tmp/diag
python -c "import torch, numpy, cv2, rosbags; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__, 'cv2', cv2.__version__)"
python -u method/checks/diagnose_dsi_and_labels.py --out tmp/diag/report.json 2>&1 | tee tmp/diag/log.txt
