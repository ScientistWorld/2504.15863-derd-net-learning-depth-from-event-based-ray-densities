# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-14 01:00] - method_runs
- Implemented the paper's normalized Sub-DSI regressor with 3D convolution, depth-axis GRU, dense output head, AdamW, and MAE training.
- Added a MC-EMVS-style argmax baseline and method-agnostic evaluator that reads prediction artifacts.

### [2026-06-14 01:00] - core_claim
- Ran DERD-Net end to end on the scaled procedural Sub-DSI benchmark.
- DERD-Net reduced normalized mean absolute error from 0.1561 for argmax to 0.0078 while keeping the same selected points and a 70.913k-parameter model.

### [2026-06-14 01:00] - core_claim_plus
- Added and ran a harder procedural Sub-DSI setting with stronger distractor peaks and higher noise.
- DERD-Net reduced normalized mean absolute error from 0.2345 for argmax to 0.0044 on the harder setting.
- `python validate.py --compare` passes, including import-separation and artifact-based evaluation checks.

## Stop Justification
- Completed at milestone `core_claim_plus`. Real MVSEC/DSEC DSI generation, multi-pixel outputs, and pose-noise studies remain documented future extensions.
