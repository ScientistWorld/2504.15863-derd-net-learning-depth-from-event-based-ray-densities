# Evaluation Targets

## Primary: mvsec_flying1_subdsi

Tests whether a submitted method can estimate depth from the DERD-Net authors' released MVSEC indoor_flying1 fused DSI volumes on held-out timestamps, using official MVSEC ground-truth depth for supervision and scoring.

- **Primary metric:** `mean_abs_error_cm` (lower is better)
- **Secondary metrics:** `median_abs_error_cm`, `bad_pix_pct`, normalized MAE, relative error, SILog, log RMSE, and delta accuracy.
- **Constraint metrics:** `selected_points_million` measures sparse-depth coverage, and `param_count_k` discourages gains that only come from scaling the lightweight local model.
- **Methods scored:** `argmax_baseline`, `derdnet_single_pixel`, the two-member `derdnet_ensemble`, and `derdnet_multi_pixel`.
- **How to run:** `bash scripts/reproduce.sh` after `scripts/download.sh` has populated `data/downloads/`.

## Secondary: synthetic_subdsi_depth

Tests whether a depth estimator can recover the correct depth from noisy local ray-density volumes where isolated high-count distractors can mislead a per-pixel maximum rule.

- **Primary metric:** `mean_abs_error_norm` (lower is better)
- **Secondary metrics:** `median_abs_error_norm`, `bad_pix_0.05_pct`, `abs_relative_error_pct`, `log_rmse_x100`, `silog_x100`, and delta accuracy.
- **Constraint metrics:** `selected_points` should remain fixed for the single-pixel benchmark, and `param_count_k` should remain small enough that improvements are not only resource scaling.
- **Methods scored:** `argmax_baseline`, `derdnet_single_pixel`, and the paper's two-member `derdnet_ensemble` variant when generated.
- **How to run:** `bash scripts/reproduce.sh`, or run `scripts/method.sh`, `scripts/baseline.sh`, and `scripts/evaluate.sh` after data generation.

## Secondary: synthetic_subdsi_hard

Tests the same depth-estimation objective under a harder procedural setting with stronger misleading ray-count peaks and weaker coherent local evidence.

- **Primary metric:** `mean_abs_error_norm` (lower is better)
- **Secondary metrics:** same depth metrics as `synthetic_subdsi_depth`
- **Constraint metrics:** `selected_points` and `param_count_k`
- **Methods scored:** `argmax_baseline`, `derdnet_single_pixel`, and the two-member `derdnet_ensemble` variant when generated.
- **How to run:** `bash scripts/run.sh` generates both procedural settings and evaluates both experiments.
