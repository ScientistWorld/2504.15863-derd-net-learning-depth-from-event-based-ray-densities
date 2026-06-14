#!/bin/bash
# End-to-end reproduction for the available Sub-DSI benchmark settings.

set -euo pipefail
cd /home/user

bash scripts/download.sh
bash scripts/run.sh
