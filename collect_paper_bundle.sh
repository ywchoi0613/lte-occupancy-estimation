#!/usr/bin/env bash
# collect_paper_bundle.sh: gather the experiment bundle that is archived with the paper.
#
#   tables/       the tables of the paper and robust5d_long.csv
#   main/         held-out evaluation: final_test_summary.json, the ten per-seed files, the
#                 six selected configurations and the run_meta_*.json of the searches
#   robustness/   per condition: results.csv, resolved_config.json,
#                 parameter_registry.csv, environment.json, tuned_model_provenance.json
#                 and the per-seed trace hashes
#   provenance/   the two Optuna journals of the hyperparameter search
#   analysis/     the scripts that rebuild the tables and check the runs
#   MANIFEST.txt  file counts, study prefixes, parameter hashes and seeds
#
# The per-slot traces (trace_seed*), the per-slot estimates (preds_seed*) and the per-seed
# directories (<prefix>_<condition>__s<seed>/) are not part of the bundle. The code and
# the seeds regenerate them, and the trace hashes identify them.
#
#   bash collect_paper_bundle.sh            # list what would be copied
#   CONFIRM=1 bash collect_paper_bundle.sh  # build the zip
set -uo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
OUT=${OUT:-paper_bundle}
ZIP=${ZIP:-lte_paper_bundle_$(date +%Y%m%d).zip}
TUNE=${TUNE:-tune_out_s3c5}
TABLES=${TABLES:-paper_tables_s3c5_cal}
ROBUST=${ROBUST:-robust_s3c5_cal}
PREFIX=${PREFIX:-s3c5}
CAL=${CAL:-s3c5_cal}

say () { printf '  %-46s %s\n' "$1" "$2"; }
sz  () { du -sh "$1" 2>/dev/null | cut -f1; }

echo "=== inputs"
missing=0
for p in "$TABLES" "$TUNE/final_test_summary.json" "tune_${PREFIX}.journal" \
         "tune_${CAL}.journal" "${ROBUST}_main"; do
  if [ -e "$p" ]; then say "$p" "OK ($(sz "$p"))"; else say "$p" "MISSING"; missing=1; fi
done
nsc=$(ls -d ${ROBUST}_*/ 2>/dev/null | grep -v "__s" | wc -l | tr -d ' ')
say "condition directories" "$nsc"
nsh=$(ls -1 "$TUNE"/final_test_summary.shard_*.json 2>/dev/null | wc -l | tr -d ' ')
say "held-out per-seed files" "$nsh"

if [ "${CONFIRM:-0}" != "1" ]; then
  echo
  echo "=== nothing copied. To build the zip: CONFIRM=1 bash collect_paper_bundle.sh"
  [ "$missing" = 1 ] && echo "    (inputs are missing)"
  exit 0
fi

rm -rf "$OUT"
mkdir -p "$OUT"/{tables,main,robustness,provenance,analysis}

cp -r "$TABLES"/. "$OUT/tables/" 2>/dev/null

cp "$TUNE"/final_test_summary*.json "$OUT/main/" 2>/dev/null
for br in cell_xgb perue_xgb cell_lstm perue_lstm; do
  cp "$TUNE/best_${PREFIX}_${br}_AB.json" "$TUNE"/run_meta_${PREFIX}_${br}_w*.json "$OUT/main/" 2>/dev/null
done
for br in hybrid_xgb hybrid_lstm; do
  cp "$TUNE/best_${CAL}_${br}_AB.json" "$TUNE"/run_meta_${CAL}_${br}_w*.json "$OUT/main/" 2>/dev/null
done
cp "$TUNE"/run_meta_${CAL}_final_w*.json "$OUT/main/" 2>/dev/null

for d in $(ls -d ${ROBUST}_*/ 2>/dev/null | grep -v "__s"); do
  n=$(basename "$d")
  mkdir -p "$OUT/robustness/$n"
  for f in results.csv resolved_config.json tuned_model_provenance.json \
           parameter_registry.csv environment.json; do
    [ -f "$d$f" ] && cp "$d$f" "$OUT/robustness/$n/"
  done
  cp "$d"truth_hashes_seed*.json "$OUT/robustness/$n/" 2>/dev/null
done

cp tune_${PREFIX}.journal tune_${CAL}.journal "$OUT/provenance/" 2>/dev/null

for f in make_robust5d_tables.py check_single_axis.py count_trials.py \
         run_paper5d_controlled.sh run_robustness5d_controlled_seeds.sh; do
  [ -f "$f" ] && cp "$f" "$OUT/analysis/"
done

{
  echo "created  $(date '+%F %T')"
  echo
  echo "[contents]"
  printf "  tables      %s tex files, %s\n" \
    "$(ls -1 "$OUT"/tables/*.tex 2>/dev/null | wc -l | tr -d ' ')" "$(sz "$OUT/tables")"
  printf "  main        %s per-seed files, %s selected configurations, %s\n" \
    "$(ls -1 "$OUT"/main/final_test_summary.shard_*.json 2>/dev/null | wc -l | tr -d ' ')" \
    "$(ls -1 "$OUT"/main/best_*_AB.json 2>/dev/null | wc -l | tr -d ' ')" "$(sz "$OUT/main")"
  printf "  robustness  %s conditions, %s\n" \
    "$(ls -1d "$OUT"/robustness/*/ 2>/dev/null | wc -l | tr -d ' ')" "$(sz "$OUT/robustness")"
  printf "  provenance  %s\n" "$(sz "$OUT/provenance")"
  printf "  analysis    %s scripts\n" "$(ls -1 "$OUT"/analysis 2>/dev/null | wc -l | tr -d ' ')"
  echo
  echo "[evaluation under varying conditions]"
  sed 's/^/  /' "$OUT/tables/PROTOCOL.txt" 2>/dev/null
  echo
  echo "[held-out evaluation]"
  "$PY" - "$OUT/main/final_test_summary.json" <<'PYEOF' 2>/dev/null
import json, sys
m = json.load(open(sys.argv[1]))["meta"]
for k in ("study_prefix", "base_study_prefix", "horizon", "train_ratio", "test_seeds"):
    print(f"  {k}: {m.get(k)}")
PYEOF
} > "$OUT/MANIFEST.txt" 2>&1

rm -f "$ZIP"
zip -qr "$ZIP" "$OUT"
echo
echo "=== done: $ZIP  ($(sz "$ZIP"))"
echo
cat "$OUT/MANIFEST.txt"
echo
echo "To rebuild the tables from the bundle:"
echo "  unzip $ZIP && cd $OUT"
echo "  python analysis/make_robust5d_tables.py --prefix robustness/robust_${CAL} \\"
echo "      --params-dir main --out tables_rebuilt"
