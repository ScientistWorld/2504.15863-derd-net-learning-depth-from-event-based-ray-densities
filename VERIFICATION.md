# Verification Report

## Initial Assessment

The workspace started at `core_claim`, and that milestone is justified. The implementation runs the paper's ray-density depth-learning method on a real MVSEC indoor_flying1 Sub-DSI subset, writes method artifacts, and evaluates those artifacts through method-independent evaluators. The main validator passes, including reference/scores schema checks, import-separation checks, output-use checks, and train/test split checks.

## Issues Found

- Minor: `briefing/evaluation.md` contained paper-specific wording and described an older artifact contract where labels could be supplied by a method output. That was too close to method/paper context for a strict from-scratch view.
- Minor: `scoring/CONSTRAINTS.md` also described the older target-in-artifact contract instead of requiring labels to come from the fixed benchmark data.
- Cosmetic cleanup: tracked raw trajectory JSONL logs were present/deleted in the worktree and should not be part of the reusable gym.
- Non-blocking: root-level `README.md` and `manifest.json` appear as pre-existing system/metadata dirty entries in this environment and were left untouched.

## Fixes Applied

- Reworded `briefing/evaluation.md` to describe the task and artifact format without naming the paper's method or authors in the method-agnostic section.
- Updated `scoring/CONSTRAINTS.md` so scoring clearly uses fixed benchmark labels and ignores any submitted target arrays.
- Removed tracked raw trajectory logs from version control.
- Re-verified `scripts/download.sh` URLs with HTTP HEAD requests and confirmed no committed `shared/` references in method, eval, baseline, scripts, data, scoring, or briefing files.
- Ran `python validate.py --compare`; it passes.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and from-scratch modes. The active score measures depth-error improvement over a nonlearned ray-density baseline while retaining constraint metrics for valid-pixel coverage and model size. Evaluation reads method outputs rather than re-running the method, and the train/test split artifacts are complete and synchronized.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: the executable benchmark uses a reduced public MVSEC indoor_flying1 Sub-DSI subset and chronological split rather than the full MVSEC/DSEC cross-validation protocol.
