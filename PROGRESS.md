# Progress

## What Works

- Paper analyzed from the provided markdown and official GitHub project page.
- Official notebook repository was inspected for architecture details, then excluded from git because it is an upstream fetched resource.
- Implemented DERD-Net's single-pixel architecture in `method/derdnet/model.py`: normalized Sub-DSI input, 3D convolution, depth-axis GRU, dense regression head.
- Implemented a procedural Sub-DSI benchmark in `data/synthetic_dsi.py` that creates noisy ray-density volumes with distractor peaks.
- Added a harder procedural setting with stronger distractor peaks and higher noise for a `core_claim_plus` follow-up.
- Implemented the MC-EMVS-style argmax baseline in `baseline/argmax/run_argmax.py`.
- Implemented method-agnostic evaluation in `eval/`, reading prediction artifacts and writing `scoring/scores.json`.
- Hardened the top-level evaluator so `scoring/scores.json` reads predictions from method artifacts but labels, masks, and coordinates from the neutral dataset file instead of trusting method-owned label arrays.
- Added optional two-member ensemble training matching the paper's ensemble-learning procedure: two DERD-Net instances train on disjoint training subsets and predictions are averaged at inference.
- Hardened evaluation so missing expected prediction artifacts fail the run instead of silently producing incomplete scores.
- Downloaded verified official data for the real MVSEC path: MVSEC `indoor_flying1_gt.bag` and the 205 available fused `indoor_flying1` DSI files from the DERD-Net authors' public WebDAV share; `scripts/download.sh` can repopulate them on a fresh clone.
- Implemented `data/mvsec_dsi_dataset.py`, which builds paper-style Sub-DSI train/validation/test splits from the real DSIs and ground-truth depth, including adaptive confidence thresholding, 7x7 local volumes, argmax baseline targets, and 3x3 multi-pixel labels.
- Added multi-pixel DERD-Net training/evaluation support and physical centimeter metrics for MVSEC scoring.
- Continued audit found that the prior MVSEC split interleaved adjacent timestamps and that synthetic smoke-test scores were still present as active scoring targets. The active target is now the paper-derived MVSEC experiment, with a chronological block split and unique-coordinate coverage for multi-pixel outputs.
- Prepared a second MVSEC indoor_flying1 setting using the paper's denser adaptive filter regime (`F_denser`: filter size 9, threshold offset -10), and updated the evaluator so each scored experiment can point at its own neutral dataset file.

## Results

GPU job `3c8d65d5-958` completed successfully and passed `python validate.py --compare`. GPU job `19d0f5c1-9eb` expanded the run to both procedural settings and also passed `python validate.py --compare`. GPU job `0a681da4-e11` reran both settings with the paper's two-model ensemble-learning variant and passed `python validate.py --compare`.

| Experiment | Method | Mean Abs Error (norm) | Bad Pix 0.05 (%) | Abs Rel (%) | SILog x100 | Points | Params (k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic_subdsi_depth | argmax_baseline | 0.1561 | 46.95 | 50.05 | 66.99 | 2000 | 0.000 |
| synthetic_subdsi_depth | derdnet_single_pixel | 0.0078 | 0.00 | 3.05 | 4.06 | 2000 | 70.913 |
| synthetic_subdsi_depth | derdnet_ensemble | 0.0089 | 0.30 | 4.07 | 8.14 | 2000 | 141.826 |
| synthetic_subdsi_hard | argmax_baseline | 0.2345 | 71.00 | 74.68 | 81.51 | 2000 | 0.000 |
| synthetic_subdsi_hard | derdnet_single_pixel | 0.0044 | 0.05 | 1.68 | 3.67 | 2000 | 70.913 |
| synthetic_subdsi_hard | derdnet_ensemble | 0.0087 | 0.30 | 3.71 | 7.31 | 2000 | 141.826 |

These runs verify that the implemented DERD-Net computation executes end to end and beats a direct ray-density argmax baseline on nontrivial procedural Sub-DSI data. A later audit found that synthetic-only evidence is not sufficient for the paper's core MVSEC claim, so the active scoring target was moved to a real MVSEC-derived benchmark.

An audit on 2026-06-14 found that `reference.json` weighted unexecuted MVSEC/DSEC reference-only tables too heavily and that the evaluator silently skipped missing artifacts. These were fixed before the ensemble rerun. A continuation audit found that using procedural targets in `reference.json` was still not acceptable because reference numbers must come from the paper, and that the real MVSEC split used adjacent interleaved timestamps. `reference.json` now contains paper-reported values only, and the active executable target is a chronological held-out MVSEC indoor_flying1 Sub-DSI run.

The ensemble implementation reproduces the paper's disjoint-subset two-network averaging procedure and remains far better than the argmax baseline on the procedural smoke benchmark. On this small procedural benchmark it did not improve over the single model, likely because the single model already nearly saturates the task while each ensemble member sees half the training data.

GPU job `49eb7228-2ae` completed the real MVSEC `mvsec_flying1_subdsi` experiment and passed `python validate.py --compare`. It built samples from all 205 released fused indoor_flying1 DSI files, using non-adjacent chronological blocks with 42,405 train samples, 9,722 validation samples, and 13,285 test samples.

| Experiment | Method | MAE Reduction vs Argmax (%) | Mean Abs Error (cm) | Median Abs Error (cm) | Bad Pix (%) | Abs Rel (%) | Delta 1.25 (%) | Unique Points | Params (k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mvsec_flying1_subdsi | argmax_baseline | - | 128.22 | 83.78 | 36.70 | 79.35 | 26.65 | 8,468 | 0.000 |
| mvsec_flying1_subdsi | derdnet_single_pixel | 84.43 | 19.97 | 11.30 | 2.42 | 8.23 | 93.14 | 8,468 | 70.913 |
| mvsec_flying1_subdsi | derdnet_ensemble | 84.52 | 19.85 | 10.59 | 2.45 | 8.38 | 92.83 | 8,468 | 141.826 |
| mvsec_flying1_subdsi | derdnet_multi_pixel | 82.17 | 22.86 | 13.53 | 3.01 | 9.16 | 91.94 | 17,926 | 71.721 |

The real-data results support the core claim: the implemented DERD-Net computation substantially improves held-out MVSEC depth accuracy over the direct ray-density argmax baseline, while the scoring file also tracks parameter count and sparse-output coverage constraints. The executable primary metric is relative MAE reduction versus the evaluated argmax baseline; raw centimeter errors remain reported as secondary metrics. Absolute errors are worse than the paper's Table 12 numbers because this gym uses a reduced public indoor_flying1 DSI subset with a same-sequence chronological split and much sparser sampled evaluation points, but the relative effect is large and comes from the paper's actual method rather than a surrogate.

The next submitted job targets `mvsec_flying1_subdsi_fdenser`, a denser-filter variant drawn from the paper's Table 12 settings. This is intended to test `core_claim_plus`; no milestone above `core_claim` is claimed until that job writes reproducible scores.

## Remaining

- Immediate next step: run and evaluate `mvsec_flying1_subdsi_fdenser` to test whether the core claim holds under the paper's denser point-selection setting.
- Future expansion: add more MVSEC sequences and DSEC DSIs to reproduce the paper's full cross-validation protocol.
- Future expansion: tune or scale the ensemble setting so that the paper's ensemble-improvement claim can be tested on a less saturated benchmark.
- Future expansion: reproduce the paper's pose-noise robustness experiments.

## Issues

- The full MVSEC/DSEC raw datasets are large. This workspace now uses the authors' released indoor_flying1 fused DSI subset plus official MVSEC ground truth for the first real experiment.
- PyTorch is not installed on the login environment, so model execution is deferred to the compute container.
- The completed real MVSEC run covers one sequence and one chronological split. A second denser-filter setting is prepared for the next job, so the current verified milestone remains `core_claim` until those results return.
- The two-model ensemble runs and is scored. It is marginally best on mean/median centimeter error in the real MVSEC run, but not across every secondary metric.
- A packaging audit found that `scripts/run.sh` refreshed train/test split scores but not the main `scoring/scores.json`; `scripts/run.sh` now calls `scripts/evaluate.sh` after the split evaluators and passes the generated dataset path explicitly into evaluation.

## Deviations from Paper

- **Dataset scale:** The paper evaluates on MVSEC indoor_flying and DSEC Zurich_City_04_a. The runnable real experiment uses the 205 released fused DSI files from MVSEC indoor_flying1 rather than the full cross-validation suite, to fit the current compute budget while preserving the paper's Sub-DSI procedure.
- **Split protocol:** The paper reports sequence-level cross-validation. The active real job has public DSI files for one sequence, so it uses separated chronological train/validation/test blocks with gap regions to avoid adjacent-frame leakage.
- **Scope:** The completed real job covers single-pixel DERD-Net, two-model ensemble, and the multi-pixel variant on one MVSEC sequence. DSEC and pose-noise robustness remain future expansion targets.
- **Algorithm:** The core computation is not replaced: the implemented model is the paper's 3D-conv plus GRU Sub-DSI regressor trained with MAE/AdamW.
