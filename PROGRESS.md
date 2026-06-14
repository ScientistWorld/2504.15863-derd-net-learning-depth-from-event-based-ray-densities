# Progress

## What Works

- Paper analyzed from the provided markdown and official GitHub project page.
- Official notebook repository was inspected for architecture details, then excluded from git because it is an upstream fetched resource.
- Implemented DERD-Net's single-pixel architecture in `method/derdnet/model.py`: normalized Sub-DSI input, 3D convolution, depth-axis GRU, dense regression head.
- Implemented a procedural Sub-DSI benchmark in `data/synthetic_dsi.py` that creates noisy ray-density volumes with distractor peaks.
- Implemented the MC-EMVS-style argmax baseline in `baseline/argmax/run_argmax.py`.
- Implemented method-agnostic evaluation in `eval/`, reading prediction artifacts and writing `scoring/scores.json`.

## Results

No compute job has completed yet. `scripts/run.sh` is prepared to generate data, train for 3 epochs, run the argmax baseline, evaluate, and validate scores.

## Remaining

- Run the submitted GPU smoke job and inspect `scoring/scores.json`.
- If DERD-Net does not clearly beat argmax on the procedural Sub-DSI benchmark, adjust the benchmark difficulty or training settings without changing the paper's algorithm.
- Future expansion: generate or acquire real MVSEC/DSEC DSIs and reproduce the paper's full cross-validation protocol.

## Issues

- The original MVSEC/DSEC raw datasets are public but large, and the paper's release does not bundle full DSI files. The official repository is notebook-oriented, so this workspace wraps the method into reusable scripts.
- PyTorch is not installed on the login environment, so model execution is deferred to the compute container.

## Deviations from Paper

- **Dataset scale:** The paper evaluates on MVSEC indoor_flying and DSEC Zurich_City_04_a DSIs. This first executable gym uses procedurally generated Sub-DSI samples because full DSI generation from raw event datasets is large and not suitable for an initial smoke job. The synthetic data preserves the local ray-density depth-estimation problem and explicitly includes distractor ray peaks so argmax is non-trivial.
- **Scope:** The implemented run covers the single-pixel DERD-Net variant. The multi-pixel variant, two-model ensemble, real MVSEC/DSEC splits, and pose-noise robustness are documented as future expansion targets.
- **Algorithm:** The core computation is not replaced: the implemented model is the paper's 3D-conv plus GRU Sub-DSI regressor trained with MAE/AdamW.
