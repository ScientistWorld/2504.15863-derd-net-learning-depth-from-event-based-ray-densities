# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-14 01:29] - method_runs
- Implemented DERD-Net single-pixel, ensemble, and multi-pixel Sub-DSI training paths.
- Verified the actual DERD-Net computation runs end to end on procedural Sub-DSI data.
- Added the real MVSEC indoor_flying1 Sub-DSI builder and prepared a compute job to test the core claim on official data.

### [2026-06-14 02:30] - method_runs
- Audited the continuation workspace and kept the milestone at `method_runs` because completed scores were procedural only.
- Replaced active synthetic scoring targets with paper-reported MVSEC/DSEC references and fixed the executable MVSEC split to use non-adjacent chronological blocks.
- Prepared a real MVSEC job to test whether DERD-Net beats the argmax ray-density baseline on held-out official data.

### [2026-06-14 02:56] - core_claim
- Job `49eb7228-2ae` completed successfully on one GPU and passed `python validate.py --compare`.
- Built a real MVSEC indoor_flying1 held-out Sub-DSI benchmark from 205 released fused DSI files: 42,405 train samples, 9,722 validation samples, and 13,285 test samples.
- DERD-Net single-pixel and ensemble variants reduced held-out mean absolute error from the argmax baseline's 128.22 cm to 19.97 cm and 19.85 cm, respectively.
- The multi-pixel DERD-Net variant also beat the baseline at 22.86 cm MAE while increasing unique scored output coverage from 8,468 to 17,926 points.

### [2026-06-14 03:20] - core_claim
- Kept the verified milestone at `core_claim`.
- Prepared support for future multi-setting evaluation and fixed the job script so training and evaluation use the same generated dataset paths instead of relying on stale evaluator defaults.
- Final verification kept only the completed `mvsec_flying1_subdsi` experiment as an active target because the denser-filter setting has not produced scores.

## Current Limitation
- The completed executable benchmark covers one MVSEC sequence and one chronological split, so `core_claim_plus` is not claimed.
