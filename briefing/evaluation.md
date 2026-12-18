# Evaluation

## Data and Protocol

The data is public MVSEC stereo event data of an indoor drone flying in one room. Ray-density volumes (100 depth planes, 1-6.5 m, plane k at 1 + 5.5·k/99 m, 1 s of left and right events centred on each ground-truth depth timestamp, fused across the two cameras) are rebuilt from the raw recordings and the ground-truth poses by `data/build_mvsec_xseq.py`. They are stored as 9x9-pixel crops (`(N, 100, 9, 9)`, float16, unnormalised ray counts) around selected pixels in `data/mvsec_xseq/{train,val,test}`. `data/mvsec_xseq.py` loads them.

Pixels are selected with two fixed adaptive-threshold rules on the per-pixel maximum ray density:
- F_orig: the original, sparse selection.
- F_denser: a roughly 3x denser selection.

| split | recordings | frames | rows | labels |
|---|---|---|---|---|
| train | indoor_flying2 + 3 (flight part before the last 13.5 s) | 1,324 (every 2nd depth frame) | 391,200 F_denser pixels with ground truth | visible (`labels.npz`) |
| val | last 12 s of indoor_flying2 and 3 | 61 (every 8th frame) | 58,365 | visible |
| test (hidden) | indoor_flying1, whole flight | 159 (every 8th frame) | 198,534 | hidden |

Every row is labelled with the pixel-set flags `in_forig` / `in_fdenser`. Ground truth is the official MVSEC LiDAR depth, undistorted to the volume's pinhole camera.

## Prediction Format

Every method writes one directory `checkpoints/mvsec_xseq/<method>/` holding `val_predictions.npz` and `test_predictions.npz`. Each holds:
- `depth_m`: shape `(N,)`, metric depth in metres at the centre pixel of each row, in row order;
- `depth_3x3_m`: shape `(N, 9)`, depth of the 3x3 neighbourhood, row-major with the centre at index 4.

Values are clipped to the volume's range [1, 6.5] m before scoring. The directory name is the method key in the score files.

A run fails when either file is missing, mis-shaped or non-numeric, or contains any non-finite or non-positive value. A failed run gets the worst attainable value of every metric in every experiment.

## Experiments and Metrics

| experiment | weight | rows | scored output |
|---|---|---|---|
| `mvsec_xseq_forig` | 0.45 | F_orig pixels | `depth_m` |
| `mvsec_xseq_fdenser` | 0.35 | F_denser pixels | `depth_m` |
| `mvsec_xseq_forig_multipixel` | 0.20 | 3x3 neighbourhoods of F_orig pixels | `depth_3x3_m` |

Only pixels with valid ground truth are scored.

Metrics:
- **Primary:** mean absolute error (cm).
- **Also reported:** relative MAE reduction vs the experiment's fixed baseline (%). With the baseline fixed per slice it ranks methods exactly like the MAE, so it carries no extra weight.
- **Other metrics:**
  - mean and median absolute error (cm);
  - bad-pixel rate: disparity error > 5 px and > 5 % of the true disparity, with the MVSEC stereo baseline and focal length;
  - SILog ×100;
  - absolute error divided by the estimated depth (%);
  - log RMSE ×100;
  - δ < 1.25, 1.25², 1.25³.

Coefficients are in `scoring/reference.json`.

## Baselines

The evaluator computes the baselines itself, from the answer file:
- `mc_emvs_argmax`: depth of the plane with the most rays, per pixel.
- `mc_emvs_argmax_mf`: for the neighbourhood experiment, the centre's argmax depth copied to the 3x3.

## Running

`bash scripts/evaluate_train.sh` scores every method directory on the validation rows and writes `scoring/scores_train.json`. `bash scripts/evaluate_test.sh` scores the hidden flight and writes `scoring/scores_test.json`. Both take no arguments; `PRED_ROOT` changes the directory that is scanned.
