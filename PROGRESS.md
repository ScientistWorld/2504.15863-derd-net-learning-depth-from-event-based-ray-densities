# Progress

## Current state (hardening iteration, 2026-12-18)

### Data
- `data/mvsec_io.py` reads the raw MVSEC ROS bags: events, poses, depth.
- `data/emvs_dsi.py` builds fused stereo DSIs on the GPU. It is validated against the authors' released indoor_flying1 DSIs (`data/dsi_generator_validation.json`).
- `data/build_mvsec_xseq.py` builds the cross-sequence benchmark into `data/mvsec_xseq/` (gitignored, about 10 GB):

  | split | source | frames | rows |
  |---|---|---|---|
  | train | indoor_flying2+3 | 1,324 | 391,200 |
  | val | indoor_flying2+3 | 61 | 58,365 |
  | test | indoor_flying1 | 159 | 198,534 |

- The selected rows are frozen in `data/mvsec_xseq_rows.npz`.

### Evaluation
- Hidden-test answers: `eval/test/test_labels.npz`, from the indoor_flying1 GT bag in `eval/test/downloads/`.
- Train-slice answers: `eval/train/val_labels.npz`.
- `scripts/evaluate_{train,test}.sh` score every method directory under `checkpoints/mvsec_xseq/`.

### Method
- `method/derdnet/` implements DERD-Net with the paper's settings: the authors' architecture, linear output, F_denser training pixels, even/odd ensemble learning, and single- and multi-pixel heads.

### Hardening
- `method/checks/hardening.sh` runs seeds, variants, shortcut probes and the authors' weights. `eval/test/paired_compare.py` does the paired comparisons. Results are in `notes/hardening/` and `HARDENING.md`.

## Results (job 8d310533-c58, hidden test, indoor_flying1)

| experiment | argmax baseline MAE | DERD-Net (seed 0) MAE | reduction | 3 seeds | paper |
|---|---|---|---|---|---|
| F_orig | 25.93 cm | 17.19 cm | 33.7 % | 37.6 ± 3.6 % | 48.1 % |
| F_denser | 34.64 cm | 21.66 cm | 37.5 % | 40.3 ± 2.7 % | 52.7 % |
| 3x3 multi-pixel (vs argmax + MF) | 26.07 cm | 15.91 cm | 39.0 % | 39.2 ± 0.8 % | 47.4 % |

The 9x9 Sub-DSI variant (paper Tab. 6) reaches 44.5 / 48.0 / 44.9 %.

## Reproduce

```
bash scripts/download.sh   # MVSEC bags, authors' repo, optional released DSIs
bash scripts/run.sh        # build data + answers, train reference, score (about 20 min on one A100)
HARDENING=1 bash scripts/run.sh   # additionally the hardening probes (about 40 min)
```

## Limitations
- Only one fold of the paper's protocol is run (indoor_flying1 as test).
- Training uses about 1/20 of the paper's training rows. The result is in the paper's direction but about 10 points below the paper's reduction.
- The authors' released weights do not transfer to the released or regenerated DSIs (see `HARDENING.md`).
