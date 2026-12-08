#!/usr/bin/env bash
# collect_figure_data.sh: gather the data files behind the result figures of the paper
# into one small directory and zip.
#
#   robust5d_long.csv        figures on varying conditions, cell scale and over-the-air
#                            impairments (from make_robust5d_tables.py)
#   final_test_summary.json  held-out error of the estimators with per-seed values
#   motivation_day.npz       one held-out day of the default setting: cell occupancy,
#                            connected-UE count and the over-the-air Hybrid-XGB estimate
#
#   bash collect_figure_data.sh          # list the inputs, copy nothing
#   CONFIRM=1 bash collect_figure_data.sh
set -uo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
OUT=${OUT:-figure_data}
ZIP=${ZIP:-figure_data.zip}
TABLES=${TABLES:-paper_tables_s3c5_cal}
TUNE=${TUNE:-tune_out_s3c5}
ROBUST=${ROBUST:-robust_s3c5_cal}
SEED=${SEED:-101}                 # seed of the one-day trace

echo "=== inputs"
ok=1
for p in "$TABLES/robust5d_long.csv" "$TUNE/final_test_summary.json" \
         "${ROBUST}_main/preds_seed${SEED}.npz"; do
  if [ -e "$p" ]; then printf '  OK      %s\n' "$p"
  else printf '  MISSING %s\n' "$p"; ok=0; fi
done

if [ "${CONFIRM:-0}" != "1" ]; then
  echo
  echo "=== nothing copied. To build the zip: CONFIRM=1 bash collect_figure_data.sh"
  exit 0
fi
[ "$ok" = 1 ] || { echo "inputs are missing; stopping."; exit 1; }

rm -rf "$OUT"; mkdir -p "$OUT"
cp "$TABLES/robust5d_long.csv" "$TUNE/final_test_summary.json" "$OUT/"

"$PY" - "$OUT" "$ROBUST" "$SEED" <<'PYEOF'
import sys
import numpy as np

out, robust, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])

# the first 86,400 slots of the test interval, i.e. the held-out fifth day
z = np.load(f"{robust}_main/preds_seed{seed}.npz")
k = int(z["split_idx"]); sl = slice(k, k + 86400)
np.savez_compressed(f"{out}/motivation_day.npz",
                    y=z["y"][sl].astype("float32"),
                    n_connected=z["n_connected"][sl].astype("float32"),
                    n_connected_b=z["n_connected_b"][sl].astype("float32"),
                    hybrid_b=z["Hybrid_XGB_B"][sl].astype("float32"),
                    seed=np.int32(seed))
print(f"  motivation_day.npz    seed {seed}, 86,400 slots of the test interval")
PYEOF

rm -f "$ZIP"; zip -qrj "$ZIP" "$OUT"
echo
echo "=== done: $ZIP"
ls -la "$OUT"
