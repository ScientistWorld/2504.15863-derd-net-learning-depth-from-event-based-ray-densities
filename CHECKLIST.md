# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json`
- [x] Workspace reference validated via `python validate.py --reference-only`
- [x] `scoring/scores.json`
- [x] `scoring/EXPERIMENTS.md`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Fixed baselines computed inside `eval/` (`scripts/baseline.sh` writes a format example)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/method.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Raw MVSEC bag readers and DSI generator implemented in `data/` (validated against the released DSIs)
- [x] Cross-sequence benchmark builder (train indoor_flying2+3, test indoor_flying1) in `data/build_mvsec_xseq.py`
- [x] All MVSEC bags, the authors' repository and the released DSIs fetched by `scripts/download.sh`
- [x] Hidden-test answers built in `eval/test/`
- [x] No pretrained models required for the default job

## Milestones
- [x] `method_runs`
- [x] `core_claim`
- [ ] `core_claim_plus`
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
