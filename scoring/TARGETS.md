# Evaluation Targets

## Primary: mvsec_flying1_subdsi

Tests whether a submitted method can estimate depth from the DERD-Net authors' released MVSEC indoor_flying1 fused DSI volumes on held-out timestamps, using official MVSEC ground-truth depth for supervision and scoring.

- **Primary metric:** `mean_abs_error_cm` (lower is better)
- **Secondary metrics:** `median_abs_error_cm`, `bad_pix_pct`, normalized MAE, relative error, SILog, log RMSE, and delta accuracy.
- **Constraint metrics:** `selected_points_million` measures sparse-depth coverage, and `param_count_k` discourages gains that only come from scaling the lightweight local model.
- **Methods scored:** `argmax_baseline`, `derdnet_single_pixel`, the two-member `derdnet_ensemble`, and `derdnet_multi_pixel`.
- **How to run:** `bash scripts/reproduce.sh` after `scripts/download.sh` has populated `data/downloads/`.
