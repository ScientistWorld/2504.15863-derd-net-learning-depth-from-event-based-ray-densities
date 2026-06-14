# Scientist Constraints

## Data

For the primary benchmark, use the MVSEC indoor_flying1 Sub-DSI splits produced by `data/mvsec_dsi_dataset.py` from the downloaded fused DSI files and official ground-truth bag. Keep the chronological block split with gap regions fixed: train at `t <= 15.5s`, validation at `16.5s <= t <= 17.5s`, and test at `t >= 18.5s`. Do not train on the test split, use adjacent held-out timestamps, change the held-out timestamp assignment, or replace the selected pixels with an easier subset. The procedural `data/synthetic_dsi.py` settings remain available as smoke tests; their generator parameters must stay fixed when comparing methods.

## Prediction Format

Write predictions to `checkpoints/<method>/predictions.npz` with a `prediction` array and optional `valid` mask. Labels and coordinates are read by the evaluator from the fixed benchmark data; if a method artifact includes target arrays, they are ignored for scoring. `scripts/evaluate.sh` must remain method-agnostic and must not import from the submitted method.

## Model Scale

For the benchmark, keep the model in the same lightweight local-depth regime: local Sub-DSI inputs, no full-frame semantic model, and no pretrained RGB or dense-depth backbone. A larger local model is only acceptable if its parameter count is reported through `param_count_k` and the improvement is evaluated against the size penalty.

## Evaluation

Evaluate on the same selected test samples and the same depth normalization. For multi-pixel outputs, coverage is the number of unique image coordinates represented in the prediction artifact, not the flattened number of output entries. Do not change the bad-pixel threshold, delta thresholds, physical depth range, or target normalization when comparing scores.

## Compliance Checklist

- [ ] Uses the provided train/validation/test split generator without test leakage
- [ ] Does not use external labeled depth data or pretrained full-frame depth models
- [ ] Writes the required prediction artifact format
- [ ] Runs through `scripts/evaluate.sh`
- [ ] Reports `param_count_k` for any learned method
