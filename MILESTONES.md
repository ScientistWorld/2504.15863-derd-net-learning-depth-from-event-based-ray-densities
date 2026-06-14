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

### [2026-06-14 01:15] - core_claim_plus
- Audited the inherited workspace after the milestone reset.
- Fixed evaluation to fail on missing expected artifacts instead of silently skipping methods.
- Added the paper's two-member ensemble-learning variant and prepared a compute job to verify it on both procedural Sub-DSI settings.

### [2026-06-14 01:25] - core_claim_plus
- GPU job `0a681da4-e11` completed successfully and passed `python validate.py --compare`.
- Scored the paper's two-member ensemble-learning variant on both procedural Sub-DSI settings.
- The ensemble remains far better than the argmax baseline but underperforms the single DERD-Net on this saturated scaled benchmark, so the milestone remains `core_claim_plus`.

## Stop Justification
- Current verified milestone is `core_claim_plus`. Real MVSEC/DSEC DSI generation, multi-pixel outputs, pose-noise studies, and a less saturated ensemble-improvement test remain documented future extensions.
