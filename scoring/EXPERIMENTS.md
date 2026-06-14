# Experiment Overview

## mvsec_flying1_subdsi

This experiment evaluates sparse event-camera depth prediction on real MVSEC indoor_flying1 data using released fused ray-density volumes and official ground-truth depth. It checks whether a method improves metric depth accuracy over a direct density-maximum baseline while preserving sparse output coverage and lightweight model size. The multi-pixel entry measures the coverage-oriented variant on the same held-out timestamps.

The current executed split uses separated chronological blocks from the public indoor_flying1 fused-DSI files: 42,405 training samples, 9,722 validation samples, and 13,285 test samples. The tracked scores show a large accuracy gap between the density-maximum baseline and learned local depth predictors, with the coverage-oriented entry reporting more unique scored output points.

## mvsec_flying1_subdsi_fdenser

This experiment repeats the real MVSEC indoor_flying1 sparse-depth evaluation with a denser confidence filter. It is intended to test whether a submitted method still improves depth accuracy over the direct density-maximum baseline while admitting more evaluated image points. The same artifact format and metrics are used so agents can compare the original and denser settings directly.

This target is prepared for the next compute job. It should be considered active only after `scoring/scores.json` includes `mvsec_flying1_subdsi_fdenser`.
