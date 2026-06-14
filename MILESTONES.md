# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-14 00:55] - none
- Read the DERD-Net paper and official project page.
- Implemented the paper's single-pixel Sub-DSI 3D-conv plus GRU model.
- Added a non-trivial procedural Sub-DSI benchmark, argmax baseline, method-agnostic evaluator, scripts, and container setup.
- Prepared a GPU smoke job; no compute result has returned yet, so no higher milestone is claimed.

### [2026-06-14 01:35] - method_runs
- GPU smoke job completed with exit code 0.
- Generated the procedural Sub-DSI benchmark, ran the argmax baseline, trained DERD-Net for 3 epochs, wrote predictions, evaluated, and passed `python validate.py --compare`.

### [2026-06-14 01:35] - core_claim
- DERD-Net's paper architecture beat the argmax ray-density baseline on the scaled single-pixel Sub-DSI benchmark.
- Mean absolute normalized depth error improved from 0.1561 for argmax to 0.0078 for DERD-Net.
- Bad-pixel rate at 0.05 normalized depth improved from 46.95% for argmax to 0.00% for DERD-Net.
- Constraint metrics were preserved: both methods evaluated 2,000 selected points, and DERD-Net remained lightweight at 70.913k parameters.

## Stop Justification
- Not stopped.
