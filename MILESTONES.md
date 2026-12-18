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

### [2026-12-18 05:30] - core_claim (hardening)
- Rebuilt the gym on the paper's cross-sequence protocol: train MVSEC indoor_flying2+3, test the unseen indoor_flying1 (159 frames covering the whole flight; 62k / 129k / 562k scored elements).
- DSIs are regenerated from the raw MVSEC bags with a generator validated against the authors' released DSIs (volume correlation 0.97–1.00). A 0.288 s label misalignment of the old gym is fixed.
- Test answers are hidden in `eval/test/`. The evaluator fixes the rows, depth range and baselines, and scores failed or invalid runs with worst values.
- The DERD-Net reference is restored to the paper's settings (linear output, F_denser training, even/odd ensemble learning). Job `8d310533-c58`, hidden test, relative MAE reduction vs argmax, seed 0 (3-seed mean in brackets):
  - F_orig: 33.7 % (37.6 ± 3.6 %);
  - F_denser: 37.5 % (40.3 ± 2.7 %);
  - multi-pixel: 39.0 % (39.2 ± 0.8 %).
- The paper's 9×9 Sub-DSI variant beats every reference seed (44.5 / 48.0 / 44.9 %). Weaker variants, shortcuts and brute force score below the reference. See `HARDENING.md`.

## Current Limitation
- One fold of the paper's three-fold cross-sequence protocol (indoor_flying1 as test).
- The reproduced reduction is about 10 points below the paper's, with about 20x less training data than the paper.
- The authors' released weights do not transfer to the released or regenerated DSIs, so they could not serve as an external check.
