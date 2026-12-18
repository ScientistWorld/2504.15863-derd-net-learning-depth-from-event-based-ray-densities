#!/bin/bash
# See make.py in this folder for what the shortcut does.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/../lib/run_shortcut.sh" "$HERE"
