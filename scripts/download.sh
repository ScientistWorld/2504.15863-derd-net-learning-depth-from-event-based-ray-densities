#!/bin/bash
# Estimated download size: 0 GB for the default procedural benchmark.
# Disk usage after generation is about 250-400 MB, depending on sample count.
#
# The official DERD-Net repository contains notebook code and small pretrained
# weights, but the default reproduction job uses generated Sub-DSI samples so it
# can run on compute nodes without internet or large MVSEC/DSEC downloads.

set -euo pipefail
cd /home/user

mkdir -p data/downloads

# No external files are required for the default benchmark. Real MVSEC/DSEC DSI
# reproduction can be added here with verified dataset URLs if expanded later.
