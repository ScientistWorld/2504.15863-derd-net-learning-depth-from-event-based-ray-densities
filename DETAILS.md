# Overview

- **Paper ID:** 2504.15863
- **Title:** DERD-Net: Learning Depth from Event-based Ray Densities
- **Domain:** Event-based vision / depth estimation / SLAM
- **TL;DR:** DERD-Net predicts depth from local DSI ray-density neighborhoods using a tiny 3D-conv plus GRU network, outperforming argmax-style event multi-view stereo depth extraction.

## Short Summary

The paper addresses event-camera depth estimation when camera poses are available and event rays can be accumulated into DSIs. Prior EMVS/MC-EMVS methods extract depth by taking the depth plane with maximum ray density, which is brittle under noise and conservative pixel selection. DERD-Net learns local patterns in normalized Sub-DSIs and predicts depth independently for selected pixels. The reported results show large error reductions on MVSEC and DSEC while maintaining or increasing the number of reconstructed points.

## Key Results

- On MVSEC stereo with original filtering, mean error drops from MC-EMVS 20.07 cm to DERD-Net 11.69 cm (indoor_flying1 as unseen test flight: 22.53 → 11.69 cm, 48 %).
- On DSEC stereo with original filtering, mean error drops from MC-EMVS 3.27 m to DERD-Net 1.61 m.
- The multi-pixel variant increases reported reconstructed points substantially while keeping errors below prior baselines.

---

# Problem Definition

## Research Question

Estimate metric depth at selected pixels of an event camera from the events of a short time window and the known camera poses. Back-projecting the events through a stack of depth planes of a reference view gives a ray-density volume (disparity space image, DSI). The task is to turn the local ray-density evidence around a pixel into an accurate depth for that pixel, and optionally for its 3x3 neighbourhood. Methods must generalise across recordings: they are developed on two flights of a scene and tested on an unseen third flight.

## Why It Matters

Event cameras keep working under fast motion and difficult lighting. Accurate depth from their sparse, asynchronous output is a building block of event-based SLAM and multi-view stereo. The classical way to read depth off a ray-density volume, taking the plane with the most rays, is brittle under noise. It also forces conservative pixel selection, which leaves the depth map sparse.

## Success Criteria

A successful method:
- makes clearly smaller depth errors than the plane-of-maximum-density rule on the same pixels of the unseen flight;
- stays accurate when depth is requested at a denser set of pixels and at whole 3x3 neighbourhoods;
- predicts a valid depth for every requested pixel, without abstaining;
- stays a light, local estimator that can run per pixel in a SLAM-style pipeline.

---

# Paper's Method

## Key Contribution

DERD-Net learns to predict depth from local event-ray density volumes instead of taking the maximum-count depth plane independently at each pixel. The design processes each selected local Sub-DSI independently, giving fixed model complexity regardless of camera resolution.

## Approach

Event streams and known poses are accumulated into disparity space images (DSIs): rays of events back-projected through a stack of depth planes of a reference view (here 100 planes between 1 and 6.5 m, left and right camera fused). Pixels with sufficient ray density are selected, and a normalized `D x 7 x 7` Sub-DSI around each selected pixel is used as one training example. DERD-Net applies a 3D convolution with kernel `(3,3,3)`, depth padding, and depth stride 2; flattens each convolved depth layer; feeds the sequence through a GRU; and regresses normalized depth with dense layers. Depth is normalised to [0, 1] over the DSI range; the output is linear and clipped to the range at test time. The single-pixel version outputs one central depth; the multi-pixel version outputs a 3x3 neighborhood. Training uses an L1 loss, AdamW (lr 1e-3, batch 64, 3 epochs), and ensemble learning: two networks trained on the even and odd DSIs, with predictions averaged.

## Main Claims

The primary claim is that learned local processing of DSIs substantially reduces depth error compared with EMVS/MC-EMVS argmax extraction. A second claim is that the approach can increase depth completeness by using denser pixel selection or multi-pixel output while keeping error below prior methods. The paper also claims the compact local architecture generalizes across MVSEC splits and remains robust to imperfect poses.

---

# Evaluation

## Data and Protocol

The data is public MVSEC stereo event data of an indoor drone flying in one room. Ray-density volumes (100 depth planes, 1-6.5 m, plane k at 1 + 5.5·k/99 m, 1 s of left and right events centred on each ground-truth depth timestamp, fused across the two cameras) are rebuilt from the raw recordings and the ground-truth poses by `data/build_mvsec_xseq.py`. They are stored as 9x9-pixel crops (`(N, 100, 9, 9)`, float16, unnormalised ray counts) around selected pixels in `data/mvsec_xseq/{train,val,test}`. `data/mvsec_xseq.py` loads them.

Pixels are selected with two fixed adaptive-threshold rules on the per-pixel maximum ray density:
- F_orig: the original, sparse selection.
- F_denser: a roughly 3x denser selection.

| split | recordings | frames | rows | labels |
|---|---|---|---|---|
| train | indoor_flying2 + 3 (flight part before the last 13.5 s) | 1,324 (every 2nd depth frame) | 391,200 F_denser pixels with ground truth | visible (`labels.npz`) |
| val | last 12 s of indoor_flying2 and 3 | 61 (every 8th frame) | 58,365 | visible |
| test (hidden) | indoor_flying1, whole flight | 159 (every 8th frame) | 198,534 | hidden |

Every row is labelled with the pixel-set flags `in_forig` / `in_fdenser`. Ground truth is the official MVSEC LiDAR depth, undistorted to the volume's pinhole camera.

## Prediction Format

Every method writes one directory `checkpoints/mvsec_xseq/<method>/` holding `val_predictions.npz` and `test_predictions.npz`. Each holds:
- `depth_m`: shape `(N,)`, metric depth in metres at the centre pixel of each row, in row order;
- `depth_3x3_m`: shape `(N, 9)`, depth of the 3x3 neighbourhood, row-major with the centre at index 4.

Values are clipped to the volume's range [1, 6.5] m before scoring. The directory name is the method key in the score files.

A run fails when either file is missing, mis-shaped or non-numeric, or contains any non-finite or non-positive value. A failed run gets the worst attainable value of every metric in every experiment.

## Experiments and Metrics

| experiment | weight | rows | scored output |
|---|---|---|---|
| `mvsec_xseq_forig` | 0.45 | F_orig pixels | `depth_m` |
| `mvsec_xseq_fdenser` | 0.35 | F_denser pixels | `depth_m` |
| `mvsec_xseq_forig_multipixel` | 0.20 | 3x3 neighbourhoods of F_orig pixels | `depth_3x3_m` |

Only pixels with valid ground truth are scored.

Metrics:
- **Primary:** mean absolute error (cm).
- **Also reported:** relative MAE reduction vs the experiment's fixed baseline (%). With the baseline fixed per slice it ranks methods exactly like the MAE, so it carries no extra weight.
- **Other metrics:**
  - mean and median absolute error (cm);
  - bad-pixel rate: disparity error > 5 px and > 5 % of the true disparity, with the MVSEC stereo baseline and focal length;
  - SILog ×100;
  - absolute error divided by the estimated depth (%);
  - log RMSE ×100;
  - δ < 1.25, 1.25², 1.25³.

Coefficients are in `scoring/reference.json`.

## Baselines

The evaluator computes the baselines itself, from the answer file:
- `mc_emvs_argmax`: depth of the plane with the most rays, per pixel.
- `mc_emvs_argmax_mf`: for the neighbourhood experiment, the centre's argmax depth copied to the 3x3.

## Running

`bash scripts/evaluate_train.sh` scores every method directory on the validation rows and writes `scoring/scores_train.json`. `bash scripts/evaluate_test.sh` scores the hidden flight and writes `scoring/scores_test.json`. Both take no arguments; `PRED_ROOT` changes the directory that is scanned.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 34m | **GPU**: 0.8h
- **Jobs**: 9 total (7 completed, 2 failed)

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

### [2026-12-18 05:30] - core_claim (hardening)
- Rebuilt the gym on the paper's cross-sequence protocol: train MVSEC indoor_flying2+3, test the unseen indoor_flying1 (159 frames covering the whole flight; 62k / 129k / 562k scored elements).
- DSIs are regenerated from the raw MVSEC bags with a generator validated against the authors' released DSIs (volume correlation 0.97–1.00). A 0.288 s label misalignment of the old gym is fixed.
- Test answers are hidden in `eval/test/`. The evaluator fixes the rows, depth range and baselines, and scores failed or invalid runs with worst values.
- The DERD-Net reference is restored to the paper's settings (linear output, F_denser training, even/odd ensemble learning). Job `8d310533-c58`, hidden test, relative MAE reduction vs argmax, seed 0 (3-seed mean in brackets):
  - F_orig: 33.7 % (37.6 ± 3.6 %);
  - F_denser: 37.5 % (40.3 ± 2.7 %);
  - multi-pixel: 39.0 % (39.2 ± 0.8 %).
- The paper's 9×9 Sub-DSI variant beats every reference seed (44.5 / 48.0 / 44.9 %). Weaker variants, shortcuts and brute force score below the reference. See `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: core_claim**
