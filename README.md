# DERD-Net: Learning Depth from Event-based Ray Densities

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2504.15863"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2504.15863-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2504.15863](https://arxiv.org/abs/2504.15863) |
|:---|:---|
| **Domain** | Event-based vision / depth estimation / SLAM |
| **TL;DR** | DERD-Net predicts depth from local DSI ray-density neighborhoods using a tiny 3D-conv plus GRU network, outperforming argmax-style event multi-view stereo depth extraction. |

## Summary

The paper addresses event-camera depth estimation when camera poses are available and event rays can be accumulated into DSIs. Prior EMVS/MC-EMVS methods extract depth by taking the depth plane with maximum ray density, which is brittle under noise and conservative pixel selection. DERD-Net learns local patterns in normalized Sub-DSIs and predicts depth independently for selected pixels. The reported results show large error reductions on MVSEC and DSEC while maintaining or increasing the number of reconstructed points.

## Problem

Estimate sparse or semi-dense metric depth at selected pixels from event-camera observations and known camera poses. The system should work in event-based SLAM or multi-view stereo settings where the input signal is sparse, asynchronous, noisy, and accumulated across camera motion.

## The paper's method

DERD-Net learns to predict depth from local event-ray density volumes instead of taking the maximum-count depth plane independently at each pixel. The design processes each selected local Sub-DSI independently, giving fixed model complexity regardless of camera resolution.

## Key results of the paper

- On MVSEC stereo with original filtering, mean error drops from MC-EMVS 20.07 cm to DERD-Net 11.69 cm.
- On DSEC stereo with original filtering, mean error drops from MC-EMVS 3.27 m to DERD-Net 1.61 m.
- The multi-pixel variant increases reported reconstructed points substantially while keeping errors below prior baselines.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | -8.9 |
| `gpt-5.6-luna-xhigh` | -74.0 |
| `gpt-5.6-terra-xhigh` | -143.4 |
| `gpt-5.5-xhigh` | -173.7 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2504.15863 --mode innovate --agent claude-code
sw evaluate 2504.15863
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

