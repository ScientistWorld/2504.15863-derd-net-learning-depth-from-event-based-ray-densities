#!/bin/bash
# End-to-end reproduction for the MVSEC Sub-DSI benchmark.

set -euo pipefail
cd /home/user

bash scripts/download.sh
bash scripts/run.sh
