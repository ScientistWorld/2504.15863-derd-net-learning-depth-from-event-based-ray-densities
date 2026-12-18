# Overview

- **Paper ID:** 2504.15863
- **Title:** DERD-Net: Learning Depth from Event-based Ray Densities
- **Domain:** Event-based vision / depth estimation / SLAM
- **TL;DR:** DERD-Net predicts depth from local DSI ray-density neighborhoods using a tiny 3D-conv plus GRU network, outperforming argmax-style event multi-view stereo depth extraction.

## Short Summary

The paper addresses event-camera depth estimation when camera poses are available and event rays can be accumulated into DSIs. Prior EMVS/MC-EMVS methods extract depth by taking the depth plane with maximum ray density, which is brittle under noise and conservative pixel selection. DERD-Net learns local patterns in normalized Sub-DSIs and predicts depth independently for selected pixels. The reported results show large error reductions on MVSEC and DSEC while maintaining or increasing the number of reconstructed points.

## Key Results

- On MVSEC stereo with original filtering, mean error drops from MC-EMVS 20.07 cm to DERD-Net 11.69 cm (indoor_flying1 as unseen test flight: 22.53 → 11.69 cm, 48 %).
- On DSEC stereo with original filtering, mean error drops from MC-EMVS 3.27 m to DERD-Net 1.61 m.
- The multi-pixel variant increases reported reconstructed points substantially while keeping errors below prior baselines.
