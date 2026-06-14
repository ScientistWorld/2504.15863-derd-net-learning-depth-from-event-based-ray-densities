# Evaluation Targets

## Primary: mvsec_flying1_subdsi

Tests whether a submitted method can estimate depth from the DERD-Net authors' released MVSEC indoor_flying1 fused DSI volumes on held-out timestamps, using official MVSEC ground-truth depth for supervision and scoring.

- **Primary metric:** `relative_mae_reduction_vs_argmax_pct` (higher is better). This is computed from evaluated artifacts as `(argmax_baseline_mae_cm - method_mae_cm) / argmax_baseline_mae_cm * 100`.
- **Secondary metrics:** `median_abs_error_cm`, `bad_pix_pct`, normalized MAE, relative error, SILog, log RMSE, and delta accuracy.
- **Constraint metrics:** `selected_points_million` measures sparse-depth coverage, and `param_count_k` discourages gains that only come from scaling the lightweight local model.
- **Methods scored:** `argmax_baseline`, `derdnet_single_pixel`, the two-member `derdnet_ensemble`, and `derdnet_multi_pixel`.
- **Current reproduced result:** DERD-Net single-pixel and ensemble entries reduce held-out MAE from the argmax baseline's 128.22 cm to about 20 cm on this public indoor_flying1 split, corresponding to roughly 84% relative MAE reduction. The multi-pixel entry scores more unique output points while remaining far better than the baseline.
- **How to run:** `bash scripts/reproduce.sh` after `scripts/download.sh` has populated `data/downloads/`.
