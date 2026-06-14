# Train/Test Evaluation Design Notes

## Checked

- Read `eval/train/`, `eval/test/`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` for train/test copy-paste errors, method detachment, hardcoded method selection, paper-agreement metrics, and train/test leakage.
- Confirmed both slice scripts enumerate prediction artifacts from disk and do not import from `method/`.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran static checks only: `bash -n` on both slice scripts, JSON parsing for `scoring/reference.json`, and Python syntax compilation for the two slice evaluators.

## Changed

- Fixed a label-tampering shortcut: both slice evaluators now read targets, validity masks, and coordinate coverage from the neutral dataset file `data/mvsec_flying1_dsi/test.npz` instead of trusting method-owned `predictions.npz` arrays.
- Fixed a split-tampering shortcut: train/test row selection now hashes neutral row index, labels, and coordinates rather than method-supplied `target`, `valid`, or coordinate arrays.
- Added explicit `_meta.slice` and `_meta.data_file` markers to emitted train/test score files.
- Added `--data-file` to both evaluate scripts so the neutral label source is visible and configurable.
- Tightened `scoring/reference.json`: the runnable MVSEC Sub-DSI experiment now carries effectively all weight (`0.9998`); paper-reference-only MVSEC/DSEC context experiments carry validator-minimal positive weights (`0.0001` each) with zero metric coefficients; every metric entry now has `higher_is_better`, `coefficient`, and `description`.
- Removed duplicate scoring pressure from raw `selected_points` by setting its coefficient to `0.0` while keeping `selected_points_million` as the coverage constraint.

## Runtime Concerns For Next Iteration

- I did not run the evaluators or produce scores in this design-only pass. The runner should verify that existing prediction artifacts align exactly with `data/mvsec_flying1_dsi/test.npz` targets for both single-pixel and multi-pixel outputs.
- `param_count_k` still comes from method metadata. This is useful for method-agnostic scoring, but a malicious method could under-report it unless a later runner adds artifact validation.
- The train/test split is still a deterministic 50/50 hash split over the already held-out MVSEC test artifact. That is appropriate for quick anti-shortcut scoring, but it does not add a new OOD condition beyond the paper's chronological held-out data.
