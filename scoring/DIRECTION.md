# Research Direction

## Research Problem

Improve event-camera depth estimation from local ray-density evidence produced by multi-view event accumulation. The core question is how to extract metric depth from sparse, noisy DSI volumes more accurately than a per-pixel maximum-count rule. Inference should stay sparse, local and low-complexity, and it must generalise to an unseen flight.

## Core Contribution

The paper's contribution is learned local processing of event ray-density volumes (Sub-DSIs) for depth extraction. Future work should remain in this approach family: methods that consume local DSI evidence around a pixel and infer its depth (and that of its neighbours) from the ray-density structure.

## Approach Scope

Scientists may change any of the following:
- the local network architecture and crop size;
- the loss, training schedule and data augmentation;
- the choice of training pixels and frames from the development flights (the data builder can produce more of them);
- uncertainty handling and ensembling;
- multi-pixel output heads;
- the DSI construction (from events and poses), as long as predictions are made for the fixed test rows.

The scored pixels, depth range and baselines are fixed by the evaluator.

## Out of Bounds

The following change the problem rather than improving local ray-density depth extraction, so they are out of scope:
- dense frame-based stereo;
- monocular RGB depth;
- full-scene semantic models;
- pretrained depth backbones;
- any use of the test flight's depth ground truth.
