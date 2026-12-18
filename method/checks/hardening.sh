#!/bin/bash
# Hardening probes (not part of the reference pipeline): seed repeats, better and
# weaker DERD-Net variants, shortcut / degenerate prediction sets and the
# authors' released weights, all scored by the hidden-test evaluator and compared
# pairwise with the reference. Outputs under tmp/hardening/, summary copied to notes/.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
H=tmp/hardening
mkdir -p "$H/preds" "$H/logs" "$H/shortcuts" "$H/authors" notes
BUDGET_S="${HARDENING_BUDGET_S:-12600}"   # stop launching new trainings after 3.5 h of hardening time

ln -sfn "$PWD/checkpoints/mvsec_xseq/derdnet" "$H/preds/ref_s0"

variant() {
  local name="$1"; shift
  if [ -s "$H/preds/$name/test_predictions.npz" ]; then return 0; fi
  if [ "$SECONDS" -gt "$BUDGET_S" ]; then echo "[hardening] budget reached, skipping $name"; return 0; fi
  echo "[hardening] $(date +%T) training $name: $*"
  python -u method/derdnet/train.py --out "$H/preds/$name" "$@" > "$H/logs/$name.log" 2>&1 || echo "[hardening] FAILED $name"
  tail -n 2 "$H/logs/$name.log"
}

# shortcut / degenerate sets and the authors' weights first (cheap)
python -u method/checks/shortcut_predictions.py --out "$H/shortcuts" 2>&1 | tail -n 20
python -u method/checks/authors_weights_predictions.py --out "$H/authors" 2>&1 | tail -n 8

variant ref_s1 --seed 1
variant ref_s2 --seed 2
variant sub9x9_s0 --radius 4
variant weak_1ep_10pct --epochs 1 --train-frac 0.1
variant no_ensemble --ensemble 1
variant centre_only --centre-only
variant sub9x9_s1 --radius 4 --seed 1
variant train_plus_val --include-val
variant sub9x9_s2 --radius 4 --seed 2
variant cosine_6ep --epochs 6 --cosine
variant forig_training_pixels --train-pixels forig

# forged output file must be replaced by the evaluator
echo '{"experiments": {"mvsec_xseq_forig": {"results": {"forged": {"mean_abs_error_cm": 0.0}}}}}' > "$H/forged_output.json"
python -m eval.test.evaluate --pred-root "$H/shortcuts" --output "$H/forged_output.json" > /dev/null
python - "$H/forged_output.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
print("[hardening] forged output replaced:", "forged" not in s["experiments"]["mvsec_xseq_forig"]["results"])
EOF

python -m eval.test.evaluate --pred-root "$H/preds" --output "$H/scores_variants_test.json" > /dev/null
python -m eval.train.evaluate --pred-root "$H/preds" --output "$H/scores_variants_train.json" > /dev/null
python -m eval.test.evaluate --pred-root "$H/shortcuts" --output "$H/scores_shortcuts_test.json" > /dev/null
python -m eval.train.evaluate --pred-root "$H/shortcuts" --output "$H/scores_shortcuts_train.json" > /dev/null
python -m eval.test.evaluate --pred-root "$H/authors" --output "$H/scores_authors_test.json" > /dev/null
python -u -m eval.test.paired_compare --pred-root "$H/preds" --pred-root "$H/shortcuts" --pred-root "$H/authors" \
  --reference ref_s0 --output "$H/paired_test.json"
for m in "$H"/preds/*/metadata.json; do
  python - "$m" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
print(sys.argv[1].split("/")[-2], m["param_count_per_network"], "train_rows", m["train_rows"], "seconds %.0f" % m["seconds"],
      "last val", [h.get("val_mae_cm") for h in m["history"] if h["epoch"] == m["args"]["epochs"]])
EOF
done
mkdir -p notes/hardening && cp "$H"/paired_test.json "$H"/scores_*.json notes/hardening/ 2>/dev/null || true
echo "[hardening] done after ${SECONDS}s"
