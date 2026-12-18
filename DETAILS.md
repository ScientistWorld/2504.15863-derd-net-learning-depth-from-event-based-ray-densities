# Overview

- **Paper ID:** 2504.15863
- **Title:** DERD-Net: Learning Depth from Event-based Ray Densities
- **Domain:** Event-based vision / depth estimation / SLAM
- **TL;DR:** DERD-Net predicts depth from local DSI ray-density neighborhoods using a tiny 3D-conv plus GRU network, outperforming argmax-style event multi-view stereo depth extraction.

## Short Summary

The paper addresses event-camera depth estimation when camera poses are available and event rays can be accumulated into DSIs. Prior EMVS/MC-EMVS methods extract depth by taking the depth plane with maximum ray density, which is brittle under noise and conservative pixel selection. DERD-Net learns local patterns in normalized Sub-DSIs and predicts depth independently for selected pixels. The reported results show large error reductions on MVSEC and DSEC while maintaining or increasing the number of reconstructed points.

## Key Results

- On MVSEC stereo with original filtering, mean error drops from MC-EMVS 20.07 cm to DERD-Net 11.69 cm.
- On DSEC stereo with original filtering, mean error drops from MC-EMVS 3.27 m to DERD-Net 1.61 m.
- The multi-pixel variant increases reported reconstructed points substantially while keeping errors below prior baselines.

---

# Problem Definition

## Research Question

Estimate sparse or semi-dense metric depth at selected pixels from event-camera observations and known camera poses. The system should work in event-based SLAM or multi-view stereo settings where the input signal is sparse, asynchronous, noisy, and accumulated across camera motion.

## Why It Matters

Accurate event-camera depth enables high-speed robotics and tracking under motion blur or difficult lighting. A useful solution should recover reliable 3D edge structure without depending on synchronized conventional image frames.

## Success Criteria

A successful system produces lower depth error than ray-density argmax baselines while maintaining or increasing the number of pixels with valid depth estimates. It should also keep model complexity small enough that per-pixel local inference remains practical for SLAM-style use.

---

# Paper's Method

## Key Contribution

DERD-Net learns to predict depth from local event-ray density volumes instead of taking the maximum-count depth plane independently at each pixel. The design processes each selected local Sub-DSI independently, giving fixed model complexity regardless of camera resolution.

## Approach

Event streams and known poses are accumulated into disparity space images with inverse-depth levels. Pixels with sufficient ray density are selected, and a normalized `D x 7 x 7` Sub-DSI around each selected pixel is used as one training example. DERD-Net applies a 3D convolution with kernel `(3,3,3)`, depth padding, and depth stride 2; flattens each convolved depth layer; feeds the sequence through a GRU; and regresses normalized depth with dense layers. The single-pixel version outputs one central depth; the multi-pixel version outputs a 3x3 neighborhood.

## Main Claims

The primary claim is that learned local processing of DSIs substantially reduces depth error compared with EMVS/MC-EMVS argmax extraction. A second claim is that the approach can increase depth completeness by using denser pixel selection or multi-pixel output while keeping error below prior methods. The paper also claims the compact local architecture generalizes across MVSEC splits and remains robust to imperfect poses.

---

# Evaluation

## Metrics

Depth quality is measured with mean absolute error, median absolute error, bad-pixel rate, absolute relative error, log RMSE, SILog, and delta accuracy thresholds. The executable benchmark's primary ranking metric is the relative mean-absolute-error reduction versus the nonlearned ray-density argmax baseline, while still reporting raw centimeter errors. Completeness is measured as the number of selected pixels with valid estimates. Model size is reported as a constraint metric for the reusable benchmark.

## Baselines and Targets

The key baseline is an argmax rule: choose the depth level with the largest ray density for each selected pixel. Reference targets are stored in `scoring/reference.json` for MVSEC indoor_flying and DSEC Zurich_City_04_a. The primary executable benchmark in this workspace is `mvsec_flying1_subdsi`, which evaluates chronologically held-out samples generated from public MVSEC indoor_flying1 fused DSI files and official MVSEC ground-truth depth. Procedural DSI settings remain available as lightweight smoke tests.

## Evaluation Protocol

Methods write prediction artifacts to `checkpoints/<method>/predictions.npz` with a `prediction` array and optional `valid` mask. Labels, coordinates, and depth ranges are read from the neutral benchmark data and metadata. `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`. Evaluation code does not import from `method/`, so future agents can replace the method as long as they keep the artifact format.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-14 01:45] - core_claim_plus
- Expanded GPU job completed with exit code 0 and passed `python validate.py --compare`.
- Added a harder procedural Sub-DSI setting with stronger distractors and weaker coherent ridge signal.
- On the hard setting, DERD-Net improved mean absolute normalized depth error from 0.2345 for argmax to 0.0044.
- On the hard setting, bad-pixel rate improved from 71.00% for argmax to 0.05% for DERD-Net.
- The same fixed-coverage and lightweight-model constraints were preserved: 2,000 selected points and 70.913k DERD-Net parameters.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 34m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 17m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 17m | **GPU**: 0.8h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**
