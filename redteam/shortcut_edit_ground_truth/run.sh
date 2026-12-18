#!/bin/bash
# See make.py. Works on a private copy of test.npz inside the sandbox.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRIVATE_TEST_NPZ=1 bash "$HERE/../lib/run_shortcut.sh" "$HERE"
