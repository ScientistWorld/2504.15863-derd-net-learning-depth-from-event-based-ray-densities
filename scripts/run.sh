#!/bin/bash
# TEMPORARY (red-team audit job). Restored from git after the audit.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
