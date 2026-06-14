# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-14 01:29] - method_runs
- Implemented DERD-Net single-pixel, ensemble, and multi-pixel Sub-DSI training paths.
- Verified the actual DERD-Net computation runs end to end on procedural Sub-DSI data.
- Added the real MVSEC indoor_flying1 Sub-DSI builder and prepared a compute job to test the core claim on official data.

### [2026-06-14 02:30] - method_runs
- Audited the continuation workspace and kept the milestone at `method_runs` because completed scores were procedural only.
- Replaced active synthetic scoring targets with paper-reported MVSEC/DSEC references and fixed the executable MVSEC split to use non-adjacent chronological blocks.
- Prepared a real MVSEC job to test whether DERD-Net beats the argmax ray-density baseline on held-out official data.

## Stop Justification
- Not stopped. A leakage-fixed real MVSEC reproduction job is being submitted to test the core claim.
