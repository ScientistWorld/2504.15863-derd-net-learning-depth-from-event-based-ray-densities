# Experiment Overview

All three experiments use the same task. Methods are developed on two flights of an indoor drone sequence and must estimate metric depth on an unseen third flight, from event ray-density volumes. Each experiment compares a method with the classical rule (plane of maximum ray density) on exactly the same pixels. Score files are produced by `scripts/evaluate_train.sh` (validation blocks of the development flights) and `scripts/evaluate_test.sh` (hidden flight).

## mvsec_xseq_forig (weight 0.45)

Depth at the conservative, original pixel selection: the pixels where the ray density is clearly peaked. It establishes whether a method extracts depth from the ray-density evidence more accurately than the maximum-density rule when the evidence is good. Primary metric: mean absolute depth error; the relative reduction vs that rule is reported alongside.

## mvsec_xseq_fdenser (weight 0.35)

The same question at a roughly 3x denser pixel selection, which includes many weakly supported pixels. It establishes whether accuracy holds up when completeness is raised; the rows are fixed, so completeness itself cannot be traded away.

## mvsec_xseq_forig_multipixel (weight 0.20)

Depth for the full 3x3 neighbourhood of every original-selection pixel. It establishes whether a method can densify the depth map around confident pixels better than filling the neighbourhood with the centre estimate of the classical rule.
