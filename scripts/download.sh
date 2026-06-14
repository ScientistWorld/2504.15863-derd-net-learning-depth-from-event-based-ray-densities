#!/bin/bash
# Estimated download size: about 10 GB.
# Disk usage: about 2.7 GB for MVSEC indoor_flying1 GT plus about 7.2 GB for
# 205 DERD-Net authors' fused DSI files used by the MVSEC job.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

mkdir -p data/downloads
mkdir -p data/downloads/mvsec/indoor_flying data/downloads/mvsec_flying1_dsis

fetch_file() {
  local url="$1"
  local output="$2"
  shift 2
  if [ -s "$output" ]; then
    return 0
  fi
  mkdir -p "$(dirname "$output")"
  curl --fail --location --retry 3 --continue-at - "$@" -o "$output" "$url"
}

fetch_file \
  "https://visiondata.cis.upenn.edu/mvsec/indoor_flying/indoor_flying1_gt.bag" \
  "data/downloads/mvsec/indoor_flying/indoor_flying1_gt.bag"

# Public Nextcloud/WebDAV share published by the DERD-Net authors. The share
# token is the username and the password is blank.
DERDNET_DSI_SHARE_TOKEN="${DERDNET_DSI_SHARE_TOKEN:-ak2t9zZ5CmibAnD}"
awk 'BEGIN { for (i = 0; i < 205; i++) printf "%.6fdsi_fused.npy\n", 10.5 + 0.05 * i }' |
while read -r name; do
  fetch_file \
    "https://tubcloud.tu-berlin.de/public.php/webdav/${name}" \
    "data/downloads/mvsec_flying1_dsis/${name}" \
    -u "${DERDNET_DSI_SHARE_TOKEN}:"
done
