#!/bin/bash
# Weaker variant, key idea removed: the network sees only the selected pixel's
# own ray-density column (copied into all 7x7 positions), so it cannot use the
# local Sub-DSI neighbourhood structure. Same architecture, data and schedule.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/../lib/run_variant.sh" "$HERE" "--epochs 3 --center-only"
