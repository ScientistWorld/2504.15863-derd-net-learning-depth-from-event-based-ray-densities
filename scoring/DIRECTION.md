# Research Direction

## Research Problem

Improve event-camera depth estimation from local ray-density evidence produced by multi-view event accumulation. The core question is how to extract metric depth from sparse, noisy DSI/Sub-DSI volumes more accurately than a per-pixel maximum-count rule while preserving sparse, local, low-complexity inference on real event-camera sequences.

## Core Contribution

The paper's contribution is learned local processing of event-ray density volumes for depth extraction. Future work should remain in this approach family: methods that consume local DSI/Sub-DSI evidence and infer depth from ray-density structure.

## Approach Scope

Scientists may alter the local network architecture, loss, training schedule, data augmentation, uncertainty handling, ensemble strategy, or local pixel selection policy. They may also add multi-pixel output variants or robustness tests, as long as the method remains a local DSI depth estimator and uses the same MVSEC/generated evaluation artifacts.

## Out of Bounds

Switching to dense frame-based stereo, monocular RGB depth prediction, full-scene semantic depth models, or pretrained depth backbones is out of scope. Those approaches can beat the numbers by changing the problem rather than improving local event-ray density depth extraction.
