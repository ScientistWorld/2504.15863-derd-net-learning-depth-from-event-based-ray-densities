# Train/Test Evaluation Design Notes

## Current design (hardening iteration, 2026-12-18)

**Protocol.** The paper's cross-sequence fold: train MVSEC indoor_flying2+3, test the unseen indoor_flying1.
- The train slice (`eval/train/`) scores the last 12 s of flights 2 and 3 (61 frames). Those labels are visible to methods.
- The hidden test (`eval/test/`) scores 159 frames of flight 1.

**Answers.**
- `eval/test/test_labels.npz` is built by `eval/test/build_test_labels.py` from `eval/test/downloads/indoor_flying1_gt.bag`.
- `eval/train/val_labels.npz` is copied from the visible validation split.
- Neither evaluator reads anything under `data/` or `checkpoints/` except the method's prediction arrays.

**Fixed by eval.**
- The scored rows and the pixel-set flags.
- The ground truth.
- The depth range [1, 6.5] m (predictions are clipped).
- The baselines (`mc_emvs_argmax` = DSI argmax plane depth; `mc_emvs_argmax_mf` = centre argmax copied to the 3x3).
- The metric definitions (from the authors' evaluation code).

**Discovery.**
- Every directory under the prediction root with a `{val,test}_predictions.npz` is a method.
- No method names are hardcoded.
- Directories named like a baseline are prefixed with `method_`.

**Failure.**
- A run fails on missing, unreadable or mis-shaped predictions, or on any non-finite or non-positive value.
- It then gets the worst attainable value of every metric in every experiment.
- The output file is deleted before evaluation starts.

**Independence.** `eval/train/evaluate.py` is a standalone copy of `eval/test/evaluate.py` with its own label file; the two share no code.

**Row stability.** `data/mvsec_xseq_rows.npz` freezes the selected frames and pixels, so rebuilding the inputs on another machine keeps the rows aligned with the committed answers.

**Audit tool.** `eval/test/paired_compare.py` runs paired frame-bootstrap comparisons against a chosen reference run (used for `HARDENING.md`).
