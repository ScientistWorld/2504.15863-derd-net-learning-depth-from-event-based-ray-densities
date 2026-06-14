# Evaluation

## Metrics

Depth quality is measured with mean absolute error, median absolute error, bad-pixel rate, absolute relative error, log RMSE, SILog, and delta accuracy thresholds. Completeness is measured as the number of selected pixels with valid estimates. Model size is reported as a constraint metric for the reusable benchmark.

## Baselines and Targets

The key baseline is the MC-EMVS/EMVS-style argmax rule: choose the depth level with the largest ray density for each selected pixel. Paper reference targets are stored in `scoring/reference.json` for MVSEC indoor_flying and DSEC Zurich_City_04_a. The first executable benchmark in this workspace is `synthetic_subdsi_depth`, a scaled local ray-density task that tests whether a learned depth estimator can use spatial/depth context to beat argmax under clutter.

## Evaluation Protocol

Methods write prediction artifacts to `checkpoints/<method>/predictions.npz` with `prediction`, `target`, and optional `valid` arrays. `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`. Evaluation code does not import from `method/`, so future agents can replace the method as long as they keep the artifact format.
