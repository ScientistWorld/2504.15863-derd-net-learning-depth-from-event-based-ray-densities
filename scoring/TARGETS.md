# Evaluation Targets

Task: metric depth on the unseen MVSEC indoor_flying1 flight. Development data comes from indoor_flying2 and 3, and inputs are DSI crops at fixed selected pixels. This is the paper's cross-sequence protocol (Sec. 4.3) with indoor_flying1 as the test flight. `bash scripts/reproduce.sh` downloads the data and runs everything; `bash scripts/evaluate_test.sh` rescores whatever is in `checkpoints/mvsec_xseq/`.

The primary metric of every experiment is `mean_abs_error_cm` (lower is better, coefficient 1.0) on the experiment's scored pixels.

Also reported is `relative_mae_reduction_vs_argmax_pct`:

    (baseline MAE - method MAE) / baseline MAE * 100

It uses the experiment's fixed baseline, which the evaluator computes itself. Within a slice it is an affine function of the MAE, so it ranks methods identically; its coefficient is 0 to avoid double counting. The table below quotes it because the paper's headline claims are relative reductions.

The secondary metrics come from the paper's evaluation code: median AE, bad-pix, SILog, AbsRel, log RMSE and δ thresholds. Their coefficients are in `reference.json`.

| experiment | weight | baseline | paper (indoor_flying1, Tab. 12) | reproduced reference, hidden test (seed 0) | reference over 3 seeds |
|---|---|---|---|---|---|
| `mvsec_xseq_forig` | 0.45 | argmax 25.93 cm | 48.1 % (22.53 → 11.69 cm) | **33.7 %** (17.19 cm) | 37.6 ± 3.6 % |
| `mvsec_xseq_fdenser` | 0.35 | argmax 34.64 cm | 52.7 % (31.43 → 14.86 cm) | **37.5 %** (21.66 cm) | 40.3 ± 2.7 % |
| `mvsec_xseq_forig_multipixel` | 0.20 | argmax + MF 26.07 cm | 47.4 % (23.33 → 12.27 cm) | **39.0 %** (15.91 cm) | 39.2 ± 0.8 % |

Train slice (validation blocks of flights 2/3), reference seed 0:
- F_orig: 16.2 % (16.03 vs 19.13 cm).
- F_denser: 27.5 % (18.50 vs 25.53 cm).
- Multi-pixel: 23.8 % (14.65 vs 19.22 cm).

Constraints, all enforced by the evaluator:
- every requested row gets a finite, positive depth (otherwise the whole run fails);
- the rows, ground truth, depth range [1, 6.5] m and baselines are fixed.

Methods scored by default: `derdnet` (the reproduced reference), plus the fixed baselines `mc_emvs_argmax` / `mc_emvs_argmax_mf`.
