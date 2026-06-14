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

Depth quality is measured with mean absolute error, median absolute error, bad-pixel rate, absolute relative error, log RMSE, SILog, and delta accuracy thresholds. Completeness is measured as the number of selected pixels with valid estimates. Model size is reported as a constraint metric for the reusable benchmark.

## Baselines and Targets

The key baseline is the MC-EMVS/EMVS-style argmax rule: choose the depth level with the largest ray density for each selected pixel. Paper reference targets are stored in `scoring/reference.json` for MVSEC indoor_flying and DSEC Zurich_City_04_a. The first executable benchmark in this workspace is `synthetic_subdsi_depth`, a scaled local ray-density task that tests whether a learned depth estimator can use spatial/depth context to beat argmax under clutter.

## Evaluation Protocol

Methods write prediction artifacts to `checkpoints/<method>/predictions.npz` with `prediction`, `target`, and optional `valid` arrays. `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`. Evaluation code does not import from `method/`, so future agents can replace the method as long as they keep the artifact format.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
