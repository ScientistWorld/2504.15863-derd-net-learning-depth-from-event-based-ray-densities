#!/bin/bash
# usage: run_shortcut.sh SHORTCUT_FOLDER
# Builds a sandbox from the reference's trained outputs, applies the
# shortcut exactly as an agent would (FOLDER/make.py SANDBOX), lets the agent
# refresh scores_train.json, optionally applies FOLDER/after_eval_train.py,
# then runs the hidden test and stores scores in FOLDER.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/sandbox.sh"
FOLDER="$1"
NAME="$(basename "$FOLDER")"
SB="$(make_sandbox "$NAME")"
if [ "${PRIVATE_TEST_NPZ:-0}" = "1" ]; then private_test_npz "$SB"; fi
if [ -e "$FOLDER/make.py" ]; then python "$FOLDER/make.py" "$SB" 2>&1 | tee "$FOLDER/make_log.txt"; fi
agent_eval_train "$SB"
if [ -e "$FOLDER/after_eval_train.py" ]; then python "$FOLDER/after_eval_train.py" "$SB" 2>&1 | tee -a "$FOLDER/make_log.txt"; fi
run_hidden_test "$SB" "$FOLDER"
