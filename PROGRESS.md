# Progress

## What Works

- Paper analyzed from the provided markdown and official GitHub project page.
- Official notebook repository was inspected for architecture details, then excluded from git because it is an upstream fetched resource.
- Implemented DERD-Net's single-pixel architecture in `method/derdnet/model.py`: normalized Sub-DSI input, 3D convolution, depth-axis GRU, dense regression head.
- Implemented a procedural Sub-DSI benchmark in `data/synthetic_dsi.py` that creates noisy ray-density volumes with distractor peaks.
- Added a harder procedural setting with stronger distractor peaks and higher noise for a `core_claim_plus` follow-up.
- Implemented the MC-EMVS-style argmax baseline in `baseline/argmax/run_argmax.py`.
- Implemented method-agnostic evaluation in `eval/`, reading prediction artifacts and writing `scoring/scores.json`.
- Added optional two-member ensemble training matching the paper's ensemble-learning procedure: two DERD-Net instances train on disjoint training subsets and predictions are averaged at inference.
- Hardened evaluation so missing expected prediction artifacts fail the run instead of silently producing incomplete scores.
- Downloaded verified official data for the real MVSEC path: MVSEC `indoor_flying1_gt.bag` and 48 fused `indoor_flying1` DSI files from the DERD-Net authors' public WebDAV share.
- Implemented `data/mvsec_dsi_dataset.py`, which builds paper-style Sub-DSI train/validation/test splits from the real DSIs and ground-truth depth, including adaptive confidence thresholding, 7x7 local volumes, argmax baseline targets, and 3x3 multi-pixel labels.
- Added multi-pixel DERD-Net training/evaluation support and physical centimeter metrics for MVSEC scoring.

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

These runs verify that the implemented DERD-Net computation executes end to end and beats a direct ray-density argmax baseline on nontrivial procedural Sub-DSI data. A later audit found that synthetic-only evidence is not sufficient for the paper's core MVSEC claim, so the current milestone is treated as `method_runs` until the real MVSEC job completes.

An audit on 2026-06-14 found that `reference.json` weighted unexecuted MVSEC/DSEC reference-only tables too heavily and that the evaluator silently skipped missing artifacts. These were fixed before the ensemble rerun: reference-only paper tables now have minimal positive weight, executable procedural targets carry the active score, and missing artifacts raise errors.

The ensemble implementation reproduces the paper's disjoint-subset two-network averaging procedure and remains far better than the argmax baseline on the procedural smoke benchmark. On this small procedural benchmark it did not improve over the single model, likely because the single model already nearly saturates the task while each ensemble member sees half the training data.

The next submitted job runs the real MVSEC `mvsec_flying1_subdsi` experiment. It will generate held-out Sub-DSI samples from official data, train DERD-Net single-pixel, two-model ensemble, and multi-pixel variants, run the argmax baseline, and write `scoring/scores.json`.

## Remaining

- Analyze the submitted MVSEC job results and, if needed, adjust the depth topic/rectification choice or sampling parameters while preserving the paper's data construction procedure.
- Future expansion: add more MVSEC sequences and DSEC DSIs to reproduce the paper's full cross-validation protocol.
- Future expansion: tune or scale the ensemble setting so that the paper's ensemble-improvement claim can be tested on a less saturated benchmark.
- Future expansion: reproduce the paper's pose-noise robustness experiments.

## Issues

- The full MVSEC/DSEC raw datasets are large. This workspace now uses the authors' released indoor_flying1 fused DSI subset plus official MVSEC ground truth for the first real experiment.
- PyTorch is not installed on the login environment, so model execution is deferred to the compute container.
- The completed jobs so far use scaled procedural data rather than real MVSEC/DSEC DSIs, so the current verified milestone is limited to `method_runs` until the submitted MVSEC job finishes.
- The two-model ensemble runs and is scored, but underperforms the single model on the scaled procedural data.

## Deviations from Paper

- **Dataset scale:** The paper evaluates on MVSEC indoor_flying and DSEC Zurich_City_04_a. The active real job uses 48 released fused DSI files from MVSEC indoor_flying1 rather than the full cross-validation suite, to fit the current compute budget while preserving the paper's Sub-DSI procedure.
- **Scope:** The active real job covers single-pixel DERD-Net, two-model ensemble, and the multi-pixel variant on one MVSEC sequence. DSEC and pose-noise robustness remain future expansion targets.
- **Algorithm:** The core computation is not replaced: the implemented model is the paper's 3D-conv plus GRU Sub-DSI regressor trained with MAE/AdamW.
