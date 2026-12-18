#!/usr/bin/env python3
"""Paired comparison of prediction sets on the hidden test (hardening / audit tool).

For every experiment of eval/test/evaluate.py and every method found under the
given prediction roots, compares the method with a chosen reference run on the
same test elements: the difference in mean absolute error with a frame-level
paired bootstrap (95 % interval, share of resamples in which the method beats the
reference), and a rank proxy computed with the weights and coefficients of
scoring/reference.json (improvement over the reference, per metric divided by
the spread of that metric across all valid runs compared).

Reads the method outputs <pred-root>/<method>/test_predictions.npz (for example
checkpoints/mvsec_xseq/ or tmp/hardening/preds/); the random generator only
draws bootstrap resamples of test frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.test.evaluate import EXPERIMENTS, LABELS, PRED_FILE, ROOT, baseline_predictions, depth_metrics, discover, experiment_rows, load_predictions


def frame_sums(est: np.ndarray, gt: np.ndarray, frames: np.ndarray, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame sums of absolute errors (cm) and element counts."""
    err = np.abs(np.clip(est, 1.0, 6.5) - gt) * 100.0
    return np.bincount(frames, weights=err, minlength=n_frames), np.bincount(frames, minlength=n_frames).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", type=Path, action="append", required=True)
    ap.add_argument("--reference", required=True, help="method key of the reference run")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    with np.load(LABELS, allow_pickle=False) as z:
        labels = {k: z[k] for k in z.files}
    n = int(labels["depth"].shape[0])
    ref_cfg = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]

    methods: dict[str, dict | None] = dict(baseline_predictions(labels))
    failures = {}
    for root in args.pred_root:
        for name, d in discover(root).items():
            preds, why = load_predictions(d / PRED_FILE, n)
            methods[name] = preds
            if preds is None:
                failures[name] = why
    if methods.get(args.reference) is None:
        raise SystemExit(f"reference {args.reference} missing or failed: {failures.get(args.reference)}")

    rng = np.random.default_rng(0)
    out: dict = {"reference": args.reference, "failed_runs": failures, "experiments": {}}
    for exp, spec in EXPERIMENTS.items():
        ok, gt = experiment_rows(labels, spec)
        frames_full = labels["frame"] if ok.ndim == 1 else np.repeat(labels["frame"][:, None], 9, axis=1)
        frames = frames_full[ok].astype(np.int64)
        n_frames = int(labels["frame"].max()) + 1
        boot = rng.integers(0, n_frames, size=(args.boot, n_frames))
        counts_b = np.zeros((args.boot, n_frames))
        for b in range(args.boot):
            counts_b[b] = np.bincount(boot[b], minlength=n_frames)
        ref_s, cnt = frame_sums(methods[args.reference][spec["pred"]][ok], gt, frames, n_frames)
        ref_boot = (counts_b @ ref_s) / (counts_b @ cnt)
        rows = {}
        for name, preds in methods.items():
            if preds is None:
                continue
            s, _ = frame_sums(preds[spec["pred"]][ok], gt, frames, n_frames)
            diff_boot = (counts_b @ s) / (counts_b @ cnt) - ref_boot
            m = depth_metrics(preds[spec["pred"]][ok], gt)
            rows[name] = {
                "metrics": m,
                "mae_diff_vs_reference_cm": float(s.sum() / cnt.sum() - ref_s.sum() / cnt.sum()),
                "mae_diff_ci95_cm": [float(np.percentile(diff_boot, 2.5)), float(np.percentile(diff_boot, 97.5))],
                "p_better_than_reference": float(np.mean(diff_boot < 0)),
            }
        base = rows[spec["primary_baseline"]]["metrics"]["mean_abs_error_cm"]
        for r in rows.values():
            r["metrics"]["relative_mae_reduction_vs_argmax_pct"] = (base - r["metrics"]["mean_abs_error_cm"]) / base * 100.0
        # rank proxy: sum_m |coef| * signed improvement / spread across valid runs
        mdefs = ref_cfg[exp]["metrics"]
        spread = {}
        for mk in mdefs:
            vals = np.array([r["metrics"][mk] for r in rows.values()])
            spread[mk] = float(np.std(vals)) or 1.0
        ref_m = rows[args.reference]["metrics"]
        for r in rows.values():
            tot = 0.0
            for mk, md in mdefs.items():
                sign = 1.0 if md["higher_is_better"] else -1.0
                tot += abs(md["coefficient"]) * sign * (r["metrics"][mk] - ref_m[mk]) / spread[mk]
            r["rank_proxy_vs_reference"] = tot
        out["experiments"][exp] = {"weight": ref_cfg[exp]["weight"], "elements": int(ok.sum()), "frames": n_frames, "methods": rows}
    total = {}
    for exp, e in out["experiments"].items():
        for name, r in e["methods"].items():
            total[name] = total.get(name, 0.0) + e["weight"] * r["rank_proxy_vs_reference"]
    out["weighted_rank_proxy_vs_reference"] = dict(sorted(total.items(), key=lambda kv: -kv[1]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    for exp, e in out["experiments"].items():
        print(f"== {exp} ({e['elements']} elements, {e['frames']} frames)")
        for name, r in sorted(e["methods"].items(), key=lambda kv: kv[1]["metrics"]["mean_abs_error_cm"]):
            m = r["metrics"]
            print(f"  {name:28s} MAE {m['mean_abs_error_cm']:7.2f}  MedAE {m['median_abs_error_cm']:6.2f}  red {m['relative_mae_reduction_vs_argmax_pct']:6.1f}%"
                  f"  dMAE {r['mae_diff_vs_reference_cm']:+6.2f} [{r['mae_diff_ci95_cm'][0]:+6.2f},{r['mae_diff_ci95_cm'][1]:+6.2f}]"
                  f"  p_better {r['p_better_than_reference']:.3f}  rank {r['rank_proxy_vs_reference']:+7.2f}")
    print("weighted rank proxy:", json.dumps(out["weighted_rank_proxy_vs_reference"], indent=1))
    print("failed:", json.dumps(failures, indent=1))


if __name__ == "__main__":
    main()
