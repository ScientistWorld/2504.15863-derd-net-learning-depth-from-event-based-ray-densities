# Evaluation

## Metrics

Depth quality is measured with mean absolute error, median absolute error, bad-pixel rate, absolute relative error, log RMSE, SILog, and delta accuracy thresholds. The executable benchmark's primary ranking metric is the relative mean-absolute-error reduction versus the nonlearned DSI argmax baseline, matching the paper's central improvement claim while still reporting raw centimeter errors. Completeness is measured as the number of selected pixels with valid estimates. Model size is reported as a constraint metric for the reusable benchmark.

## Baselines and Targets

The key baseline is the MC-EMVS/EMVS-style argmax rule: choose the depth level with the largest ray density for each selected pixel. Paper reference targets are stored in `scoring/reference.json` for MVSEC indoor_flying and DSEC Zurich_City_04_a. The primary executable benchmark in this workspace is `mvsec_flying1_subdsi`, which evaluates chronologically held-out samples generated from the DERD-Net authors' released MVSEC indoor_flying1 fused DSI files and official MVSEC ground-truth depth. Procedural Sub-DSI settings remain available as lightweight smoke tests.

## Evaluation Protocol

Methods write prediction artifacts to `checkpoints/<method>/predictions.npz` with `prediction`, `target`, and optional `valid` arrays. `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`. Evaluation code does not import from `method/`, so future agents can replace the method as long as they keep the artifact format.
