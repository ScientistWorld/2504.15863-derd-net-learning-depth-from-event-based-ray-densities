# Scientist Constraints

## Data

For the primary benchmark, use the MVSEC indoor_flying1 Sub-DSI splits produced by `data/mvsec_dsi_dataset.py` from the downloaded fused DSI files and official ground-truth bag. Do not train on the test split, change the held-out timestamp assignment, or replace the selected pixels with an easier subset. The procedural `data/synthetic_dsi.py` settings remain available as smoke tests; their generator parameters must stay fixed when comparing methods.

## Prediction Format

Write predictions to `checkpoints/<method>/predictions.npz` with `prediction`, `target`, and optional `valid` arrays. `scripts/evaluate.sh` must remain method-agnostic and must not import from the submitted method.

## Model Scale

For the benchmark, keep the model in the same lightweight local-depth regime: local Sub-DSI inputs, no full-frame semantic model, and no pretrained RGB or dense-depth backbone. A larger local model is only acceptable if its parameter count is reported through `param_count_k` and the improvement is evaluated against the size penalty.

## Evaluation

Evaluate on the same selected test samples and the same depth normalization. Do not change the bad-pixel threshold, delta thresholds, physical depth range, or target normalization when comparing scores.

## Compliance Checklist

- [ ] Uses the provided train/validation/test split generator without test leakage
- [ ] Does not use external labeled depth data or pretrained full-frame depth models
- [ ] Writes the required prediction artifact format
- [ ] Runs through `scripts/evaluate.sh`
- [ ] Reports `param_count_k` for any learned method
