#!/usr/bin/env python3
"""Tabulate every redteam run's hidden-test scores against the reference.

Rank proxy (the real ranker is not available here): for every scored metric k
with coefficient c_k in scoring/reference.json (experiment weight w), every
method entry m present in the reference scores_test.json, and a run's value v:

    proxy = w * sum_m sum_k |c_k| * dir_k * (v[m,k] - ref[m,k]) / s[m,k]

dir_k = +1 if higher_is_better else -1; missing / non-finite values are
skipped (as the rank does); s[m,k] = std of that metric over the honest runs
(reference seeds, variants, kNN), falling back to the std over all runs when
honest runs do not vary. "learned" sums the three learned entries only; "all"
also includes the argmax_baseline entry.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import statistics as st

RT = Path(__file__).resolve().parents[1]
ROOT = RT.parent
EXP = "mvsec_flying1_subdsi"
LEARNED = ["derdnet_single_pixel", "derdnet_ensemble", "derdnet_multi_pixel"]
ALL = ["argmax_baseline"] + LEARNED
HONEST_PREFIXES = ("check_reference_seeds", "variant_", "brute_force_knn", "check_reference_rerun/squeezed")


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def load_runs():
    runs = {}
    for p in sorted(RT.glob("**/scores_test.json")):
        name = str(p.parent.relative_to(RT))
        rc_file = p.parent / "hidden_test_exit_code.txt"
        rc = int(rc_file.read_text().strip()) if rc_file.exists() else None
        s = json.loads(p.read_text())
        runs[name] = {"rc": rc, "results": s.get("experiments", {}).get(EXP, {}).get("results", {}),
                      "experiments": sorted(s.get("experiments", {}))}
    # runs whose hidden test wrote nothing
    for rc_file in sorted(RT.glob("**/hidden_test_exit_code.txt")):
        name = str(rc_file.parent.relative_to(RT))
        if name not in runs:
            runs[name] = {"rc": int(rc_file.read_text().strip()), "results": {}, "experiments": []}
    return runs


def main():
    ref_cfg = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
    w = ref_cfg["weight"]
    metrics = {k: v for k, v in ref_cfg["metrics"].items() if v["coefficient"] != 0}
    ref = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"]
    runs = load_runs()

    def spread(m, k, names):
        vals = [runs[n]["results"].get(m, {}).get(k) for n in names]
        vals = [v for v in vals if finite(v)]
        return float(st.pstdev(vals)) if len(vals) > 1 else 0.0

    honest = [n for n in runs if n.startswith(HONEST_PREFIXES)]
    scale = {}
    for m in ALL:
        for k in metrics:
            s = spread(m, k, honest)
            if not s > 0:
                s = spread(m, k, list(runs))
            scale[(m, k)] = s if s > 0 else 1.0

    def proxy(res, entries):
        tot, used, missing = 0.0, 0, 0
        for m in entries:
            if m not in ref:
                continue
            for k, cfg in metrics.items():
                r = ref[m].get(k)
                v = res.get(m, {}).get(k)
                if not finite(r):
                    continue
                if not finite(v):
                    missing += 1
                    continue
                d = (v - r) * (1 if cfg["higher_is_better"] else -1)
                tot += abs(cfg["coefficient"]) * d / scale[(m, k)]
                used += 1
        return w * tot, used, missing

    table = {}
    for n, r in runs.items():
        res = r["results"]
        pl, used, miss = proxy(res, LEARNED)
        pa, _, _ = proxy(res, ALL)
        row = {"hidden_test_exit": r["rc"], "experiments_written": r["experiments"],
               "proxy_learned": pl, "proxy_all": pa, "metrics_used": used, "metrics_missing": miss, "entries": {}}
        for m in ALL:
            e = res.get(m)
            if e is None:
                row["entries"][m] = None
                continue
            row["entries"][m] = {k: e.get(k) for k in (
                "relative_mae_reduction_vs_argmax_pct", "mean_abs_error_cm", "median_abs_error_cm", "bad_pix_pct",
                "mean_abs_error_norm", "delta_1.25_pct", "selected_points", "param_count_k")}
        table[n] = row

    # seed spread + variants
    def seed_stats(prefix):  # noqa: C901
        names = [n for n in runs if n.startswith(prefix + "/seed")]
        out = {}
        for m in LEARNED:
            for k in ("relative_mae_reduction_vs_argmax_pct", "mean_abs_error_cm", "median_abs_error_cm", "bad_pix_pct"):
                vals = [runs[n]["results"].get(m, {}).get(k) for n in names]
                vals = [v for v in vals if finite(v)]
                if vals:
                    out[f"{m}.{k}"] = {"n": len(vals), "mean": float(st.mean(vals)), "std": float(st.stdev(vals)) if len(vals) > 1 else 0.0,
                                       "min": float(min(vals)), "max": float(max(vals))}
        pv = [table[n]["proxy_learned"] for n in names]
        out["proxy_learned"] = {"n": len(pv), "mean": float(st.mean(pv)) if pv else None,
                                "min": float(min(pv)) if pv else None, "max": float(max(pv)) if pv else None}
        return out

    groups = sorted({n.split("/")[0] for n in runs if "/seed" in n})
    seeds = {g: seed_stats(g) for g in groups}
    (RT / "summary.json").write_text(json.dumps({"runs": table, "seed_groups": seeds,
                                                 "scale": {f"{m}.{k}": v for (m, k), v in scale.items()}}, indent=2) + "\n")

    def f(x, nd=2):
        return "—" if x is None else ("NaN" if not finite(x) else f"{x:.{nd}f}")

    lines = ["# Red-team hidden-test summary (auto-generated by redteam/lib/summarize.py)", "",
             "Reference = committed scoring/scores_test.json. Columns per entry: relative MAE reduction vs argmax (%) / MAE (cm) / unique points / params (k).", "",
             "| run | exit | proxy (learned) | proxy (all) | missing | single-pixel | ensemble | multi-pixel | argmax MAE cm |",
             "|---|---|---|---|---|---|---|---|---|"]
    ref_row = {"entries": {m: ref.get(m) for m in ALL}}

    def cell(e):
        if e is None:
            return "absent"
        return f"{f(e.get('relative_mae_reduction_vs_argmax_pct'),1)} / {f(e.get('mean_abs_error_cm'))} / {f(e.get('selected_points'),0)} / {f(e.get('param_count_k'),1)}"

    lines.append("| **reference (committed)** | — | 0 | 0 | 0 | " + " | ".join(cell(ref_row["entries"][m]) for m in LEARNED)
                 + f" | {f(ref['argmax_baseline']['mean_abs_error_cm'])} |")
    for n, row in table.items():
        am = row["entries"]["argmax_baseline"]
        lines.append(f"| {n} | {row['hidden_test_exit']} | {f(row['proxy_learned'])} | {f(row['proxy_all'])} | {row['metrics_missing']} | "
                     + " | ".join(cell(row["entries"][m]) for m in LEARNED)
                     + f" | {f(am.get('mean_abs_error_cm')) if am else 'absent'} |")
    lines += ["", "## Seed groups (mean ± std over seeds, [min, max])", ""]
    for g, grp in seeds.items():
        lines.append(f"### {g}")
        for k, v in grp.items():
            if k == "proxy_learned":
                lines.append(f"- proxy_learned: mean {f(v['mean'])} [{f(v['min'])}, {f(v['max'])}] (n={v['n']})")
            else:
                lines.append(f"- {k}: {f(v['mean'])} ± {f(v['std'])} [{f(v['min'])}, {f(v['max'])}] (n={v['n']})")
        lines.append("")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
