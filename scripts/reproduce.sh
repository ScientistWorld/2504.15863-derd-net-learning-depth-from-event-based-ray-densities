#!/bin/bash
# End-to-end reproduction for the MVSEC Sub-DSI benchmark.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

bash scripts/download.sh
bash scripts/run.sh
