# Verification Report

> Superseded (2026-12-18): this report describes the previous within-flight indoor_flying1 gym. The current cross-sequence benchmark and its checks are described in `HARDENING.md` and `DESIGN_NOTES.md`.

## Initial Assessment

The workspace started at `core_claim`, and that milestone is justified. The implemented method is recognizably the paper's event ray-density depth estimator, it has been run on real MVSEC indoor_flying1 fused DSI data, and `scoring/scores.json` shows the learned variants substantially reduce held-out depth error relative to the argmax ray-density baseline. The evaluation path reads prediction artifacts and neutral labels from `data/`, and `python validate.py --compare` passes.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` listed the unfinished denser-filter setting even though `scores.json` contains only `mvsec_flying1_subdsi`. Active gym docs must correspond to scored experiments.
- Minor: `PROGRESS.md`, `MILESTONES.md`, and `action.yaml` still described a follow-up job submission rather than a final verified gym state.
- Non-blocking: reproduced `selected_points_million` is much lower than the paper tables because this gym uses a sampled public MVSEC subset rather than full-frame evaluation. This is documented as the key limitation; the active claim is based on relative depth-error reduction and within-gym coverage comparison.
- Non-blocking: root-level `README.md` and `manifest.json` appear as pre-existing device-file metadata entries in this environment and were left untouched.

## Fixes Applied

- Removed the unfinished denser-filter setting from active target and experiment documentation so `scoring/EXPERIMENTS.md` matches `scoring/scores.json`.
- Reworded progress and milestone notes to mark the denser setting as future expansion rather than a queued final-verification job.
- Set `action.yaml` to `done` with milestone `core_claim`, matching the `MILESTONES.md` header.
- Verified `scripts/download.sh` URLs with HTTP HEAD requests: both the MVSEC ground-truth bag and representative DERD-Net WebDAV DSI file return HTTP 200.
- Confirmed `python validate.py --compare` passes and no committed method/eval/baseline/script/data code references `shared/`.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and from-scratch modes for the reproduced `mvsec_flying1_subdsi` benchmark. The method-agnostic problem/evaluation files describe the task and artifact contract without exposing the paper architecture, scoring rewards depth improvement while tracking coverage and model-size constraints, and train/test evaluators read method outputs rather than re-running the method.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: the executable benchmark uses a reduced sampled MVSEC indoor_flying1 Sub-DSI subset and chronological split rather than the full MVSEC/DSEC cross-validation protocol.
