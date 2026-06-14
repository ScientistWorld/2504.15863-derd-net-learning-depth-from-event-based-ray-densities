# Experiment Overview

## synthetic_subdsi_depth

This experiment tests the central depth-estimation claim on a scaled benchmark with local ray-density volumes. It asks whether the submitted system can infer the correct depth under structured noise and distractor peaks while evaluating the same selected set of pixels as a simple reference baseline. The purpose is to measure depth accuracy and preserve the small-model, fixed-coverage constraints needed for event-SLAM-style use. The ensemble entry tests whether averaging two independently trained lightweight local estimators improves stability under the same data and coverage.

## synthetic_subdsi_hard

This experiment repeats the same local ray-density depth task under stronger distractor peaks and higher background noise. It is intended to test whether improvements persist when the highest ray-density response is less reliable, while holding fixed the selected test set size, normalized depth range, and lightweight-model constraint. The ensemble result checks whether prediction averaging remains useful in a more ambiguous ray-density regime.
