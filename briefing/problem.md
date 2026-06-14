# Problem Definition

## Research Question

Estimate sparse or semi-dense metric depth at selected pixels from event-camera observations and known camera poses. The system should work in event-based SLAM or multi-view stereo settings where the input signal is sparse, asynchronous, noisy, and accumulated across camera motion.

## Why It Matters

Accurate event-camera depth enables high-speed robotics and tracking under motion blur or difficult lighting. A useful solution should recover reliable 3D edge structure without depending on synchronized conventional image frames.

## Success Criteria

A successful system produces lower depth error than ray-density argmax baselines while maintaining or increasing the number of pixels with valid depth estimates. It should also keep model complexity small enough that per-pixel local inference remains practical for SLAM-style use.
