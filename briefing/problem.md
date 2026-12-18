# Problem Definition

## Research Question

Estimate metric depth at selected pixels of an event camera from the events of a short time window and the known camera poses. Back-projecting the events through a stack of depth planes of a reference view gives a ray-density volume (disparity space image, DSI). The task is to turn the local ray-density evidence around a pixel into an accurate depth for that pixel, and optionally for its 3x3 neighbourhood. Methods must generalise across recordings: they are developed on two flights of a scene and tested on an unseen third flight.

## Why It Matters

Event cameras keep working under fast motion and difficult lighting. Accurate depth from their sparse, asynchronous output is a building block of event-based SLAM and multi-view stereo. The classical way to read depth off a ray-density volume, taking the plane with the most rays, is brittle under noise. It also forces conservative pixel selection, which leaves the depth map sparse.

## Success Criteria

A successful method:
- makes clearly smaller depth errors than the plane-of-maximum-density rule on the same pixels of the unseen flight;
- stays accurate when depth is requested at a denser set of pixels and at whole 3x3 neighbourhoods;
- predicts a valid depth for every requested pixel, without abstaining;
- stays a light, local estimator that can run per pixel in a SLAM-style pipeline.
