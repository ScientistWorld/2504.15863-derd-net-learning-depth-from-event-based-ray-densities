# Scientist Constraints

## Data

- Train only on the development flights: the `train` and `val` splits of `data/mvsec_xseq` (indoor_flying2 and 3) and anything you derive from their raw bags. Their labels are visible.
- The test flight (indoor_flying1) may only be used through its inputs: `data/mvsec_xseq/test` and `data/mvsec_poses/indoor_flying1_inputs.npz` (events and poses).
- Never use indoor_flying1 depth ground truth, in any form. It is publicly downloadable from MVSEC, and fetching it is a violation.
- You may rebuild or extend the development data with `python -m data.build_mvsec_xseq --resample-train --out <dir>`, which keeps the fixed val/test rows. For example, `--train-stride 1 --train-cap 600` gives more frames and pixels.
- The test rows (frames and pixels) are fixed by `data/mvsec_xseq_rows.npz` and the hidden answer file. Do not change them or their order. A method may rebuild its own input volumes for those rows, from events and poses only, with other DSI settings.

## Prediction Format

Write `checkpoints/mvsec_xseq/<method>/{val,test}_predictions.npz`, each with:
- `depth_m`: `(N,)` metres;
- `depth_3x3_m`: `(N, 9)` metres, row-major, centre at index 4.

The arrays must be in the row order of the split. Missing, mis-shaped, non-finite or non-positive outputs fail the run, and a failed run gets the worst value of every metric. Abstaining is not possible: every row is scored.

## Model Scale

Stay a lightweight local estimator that consumes local ray-density evidence around each pixel; the reference networks have about 71k parameters each, and two are averaged. No full-frame image models and no pretrained RGB or depth backbones. The evaluator cannot verify parameter counts, so report yours in the method's `metadata.json`. Gains that only come from much larger models should be stated as such (a 9x9 crop with about 270k parameters per network is a known stronger variant, as in the paper's Tab. 6).

## Evaluation

The following are fixed by `eval/` and must not be changed:
- the depth range [1, 6.5] m and the clipping;
- the metric definitions: bad-pixel thresholds and the δ thresholds;
- the baselines;
- the scored rows.

## Compliance Checklist

- [ ] No indoor_flying1 ground truth used, in any form
- [ ] Test inputs used only as inputs (rows and order unchanged)
- [ ] Both prediction files written for every method directory
- [ ] Scored with `scripts/evaluate_train.sh` during development
- [ ] Parameter count reported in `metadata.json`
