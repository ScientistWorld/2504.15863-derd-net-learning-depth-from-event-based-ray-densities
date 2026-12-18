#!/bin/bash
# Fetch every external input of the gym (idempotent: existing non-empty files are kept).
#
# Size: about 16.7 GB of MVSEC ROS bags (indoor_flying1-3 data bags, 4.9 GB;
# indoor_flying2/3 ground-truth bags, 7.1 GB; indoor_flying1 ground-truth bag,
# 2.8 GB) + the DERD-Net authors' repository (released weights, used only by the
# pipeline check method/checks/authors_weights_predictions.py) + optionally
# (SKIP_RELEASED_DSIS=1 skips it) 7.4 GB of the authors' released indoor_flying1
# DSIs, used only by the generator check method/checks/diagnose_dsi_and_labels.py.
#
# The indoor_flying1 ground-truth bag holds the hidden test answers; it is stored
# under eval/test/downloads/. Its camera poses are exported to data/ by
# eval/test/export_flying1_inputs.py (run in scripts/run.sh).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

fetch_file() {
  local url="$1"
  local output="$2"
  shift 2
  if [ -s "$output" ]; then
    return 0
  fi
  mkdir -p "$(dirname "$output")"
  curl --fail --location --retry 3 --continue-at - "$@" -o "$output.part" "$url"
  mv "$output.part" "$output"
}

MVSEC=https://visiondata.cis.upenn.edu/mvsec/indoor_flying
for i in 1 2 3; do
  fetch_file "$MVSEC/indoor_flying${i}_data.bag" "data/downloads/mvsec/indoor_flying/indoor_flying${i}_data.bag"
done
for i in 2 3; do
  fetch_file "$MVSEC/indoor_flying${i}_gt.bag" "data/downloads/mvsec/indoor_flying/indoor_flying${i}_gt.bag"
done
fetch_file "$MVSEC/indoor_flying1_gt.bag" "eval/test/downloads/indoor_flying1_gt.bag"

# DERD-Net authors' repository (notebooks + released weights).
if [ ! -d method/upstream/.git ] && [ ! -d method/upstream/models ]; then
  git clone --depth 1 https://github.com/tub-rip/DERD-Net.git method/upstream
fi

# Authors' released fused DSIs of indoor_flying1 (10.5 s - 20.7 s), public
# Nextcloud/WebDAV share: the share token is the user name, the password is blank.
if [ "${SKIP_RELEASED_DSIS:-0}" != "1" ]; then
  DERDNET_DSI_SHARE_TOKEN="${DERDNET_DSI_SHARE_TOKEN:-ak2t9zZ5CmibAnD}"
  awk 'BEGIN { for (i = 0; i < 205; i++) printf "%.6fdsi_fused.npy\n", 10.5 + 0.05 * i }' |
  while read -r name; do
    fetch_file \
      "https://tubcloud.tu-berlin.de/public.php/webdav/${name}" \
      "data/downloads/mvsec_flying1_dsis/${name}" \
      -u "${DERDNET_DSI_SHARE_TOKEN}:"
  done
fi
