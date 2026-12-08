#!/usr/bin/env bash
# run_paper5d_controlled.sh: hyperparameter selection and held-out evaluation in the
# default setting (Model selection and held-out evaluation section of the paper).
#
#   Stage 1  s3c5      studies of Cell-XGB, PerUE-XGB, Cell-LSTM and PerUE-LSTM
#   Stage 2  s3c5_cal  fusion-stage studies of Hybrid-XGB and Hybrid-LSTM on the
#                      cell-level and calibrated per-UE estimates of the Stage 1
#                      configurations
#   Stage 3  held-out evaluation of the six estimators, seeds 101-110, one process per seed
#
# Development seeds 7, 13 and 42; five-day traces (432,000 slots) after one warm-up day;
# 48 completed trials per study; both observation views share the selected hyperparameters.
#
# The evaluation under varying conditions is run_robustness5d_controlled_seeds.sh.
#
#   bash run_paper5d_controlled.sh                      # print the plan, run nothing
#   CONFIRM=1 nohup bash run_paper5d_controlled.sh > paper5d.out 2>&1 &
#   STAGES="3" CONFIRM=1 bash run_paper5d_controlled.sh # held-out evaluation only
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

PY=${PY:-python}
PREFIX=${PREFIX:-s3c5}
CAL_PREFIX=${CAL_PREFIX:-${PREFIX}_cal}
OUT=${OUT:-tune_out_${PREFIX}}
LOGDIR=${LOGDIR:-logs_tune_${PREFIX}}

DEV_SEEDS=${DEV_SEEDS:-"7 13 42"}
MAIN_SEEDS=${MAIN_SEEDS:-"101 102 103 104 105 106 107 108 109 110"}
TRIALS_TOTAL=${TRIALS_TOTAL:-48}
SAMPLER_SEED=${SAMPLER_SEED:-42}
STAGES=${STAGES:-"1 2 3"}
HORIZON=${HORIZON:-432000}                # five recorded days

# Families whose studies Stages 1 and 2 run. Stage 3 needs all six studies.
TUNE_FAMILIES=${TUNE_FAMILIES:-"xgb lstm"}
has_fam () { [[ " $TUNE_FAMILIES " == *" $1 "* ]]; }

# Worker processes per study and concurrent Stage 3 processes. The limit is host memory:
# the defaults are for the 188-GB workstation of the paper. An LSTM search worker holds
# the traces of three development seeds in both views.
GPUS_XGB=${GPUS_XGB:-"0 1 2 3"}
GPUS_LSTM=${GPUS_LSTM:-"0 1 2"}
MAIN_GPUS=${MAIN_GPUS:-"0 1 2 3"}
MAIN_JOBS=${MAIN_JOBS:-2}

# ---------------------------------------------------------------- default setting
# Every LTE_* variable of the calling shell is cleared first, so that nothing inherited
# changes the simulated condition.
for v in $(env | grep '^LTE_' | cut -d= -f1); do unset "$v"; done
export LTE_ARRIVAL_PROFILE=comprehensive
export LTE_SITE_COMPOSITION=0
export LTE_SCALE_PROFILE=large
export LTE_SERVICE_MIX=balanced
export LTE_DRX_MISS=0.05
export LTE_RELEASE_FN=0.05
export LTE_RELEASE_FP=0.02
export LTE_RELEASE_DELAY=1.5
export LTE_DWELL_SCALE=1.0
export LTE_BG_MIX=balanced
export LTE_N_RESIDENTS=30
export LTE_TOTAL_DAYS=5
export LTE_WARMUP_DAYS=1
export LTE_DWELL_MIX=""              # empty = default dwell-class proportions
export LTE_USAGE_MIX=""              # empty = default usage-class proportions
export LTE_XGB_JOBS=${LTE_XGB_JOBS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

mkdir -p "$OUT" "$LOGDIR"

cat <<PLAN
[5d] hyperparameter selection and held-out evaluation, default setting
  Setting    comprehensive arrival profile | Large cell scale | default service mixture
             5 recorded days + 1 warm-up day ($HORIZON slots)
  Splits     search 60/20/20 ; held-out evaluation 80/20
  Stage 1    $PREFIX       four branch studies, ${TRIALS_TOTAL} trials each, development seeds: $DEV_SEEDS
  Stage 2    $CAL_PREFIX   two fusion-stage studies on calibrated per-UE estimates
  Stage 3    held-out evaluation, seeds: $MAIN_SEEDS  (one process per seed)
  Workers    XGB studies on '$GPUS_XGB'   LSTM studies on '$GPUS_LSTM'
  Stages to run: $STAGES     families searched: $TUNE_FAMILIES
PLAN

if [[ "${CONFIRM:-0}" != "1" ]]; then
  echo "[5d] plan only. Set CONFIRM=1 to run."
  exit 0
fi

has_stage () { [[ " $STAGES " == *" $1 "* ]]; }

# ---------------------------------------------------------------- Stage 1: branch studies
if has_stage 1; then
  echo "[5d] Stage 1/3: cell-level and per-UE studies ($PREFIX), families: $TUNE_FAMILIES"
  # The XGB and LSTM calls write different studies into one journal. The second call
  # passes RESUME=1 only to reopen the journal file.
  if has_fam xgb; then
    PREFIX="$PREFIX" GPU_LIST="$GPUS_XGB" RESUME="${RESUME_TUNE:-0}" \
      BRANCHES="cell_xgb perue_xgb" \
      TRIALS_TOTAL="$TRIALS_TOTAL" SAMPLER_SEED="$SAMPLER_SEED" \
      DEV_SEEDS="$DEV_SEEDS" TUNE_HORIZON="$HORIZON" OUT="$OUT" LOGDIR="$LOGDIR" \
      bash run_tuning_parallel.sh
  fi
  if has_fam lstm; then
    PREFIX="$PREFIX" GPU_LIST="$GPUS_LSTM" RESUME=1 \
      BRANCHES="cell_lstm perue_lstm" \
      TRIALS_TOTAL="$TRIALS_TOTAL" SAMPLER_SEED="$SAMPLER_SEED" \
      DEV_SEEDS="$DEV_SEEDS" TUNE_HORIZON="$HORIZON" OUT="$OUT" LOGDIR="$LOGDIR" \
      bash run_tuning_parallel.sh
  fi
  ls -1 "$OUT"/best_${PREFIX}_*_AB.json
fi

# ---------------------------------------------------------------- Stage 2: fusion stage
if has_stage 2; then
  echo "[5d] Stage 2/3: fusion-stage studies ($CAL_PREFIX), families: $TUNE_FAMILIES"
  # bash applies the assignments of a command prefix from left to right, so the branch
  # prefix is copied before PREFIX is set to the fusion-stage prefix.
  BASE_FOR_CAL="$PREFIX"
  if has_fam xgb; then
    PREFIX="$CAL_PREFIX" BASE_PREFIX="$BASE_FOR_CAL" GPU_LIST="$GPUS_XGB" \
      RESUME="${RESUME_TUNE:-0}" BRANCHES="hybrid_xgb" \
      TRIALS_TOTAL="$TRIALS_TOTAL" SAMPLER_SEED="$SAMPLER_SEED" \
      DEV_SEEDS="$DEV_SEEDS" TUNE_HORIZON="$HORIZON" OUT="$OUT" LOGDIR="$LOGDIR" \
      bash run_tuning_parallel.sh
  fi
  if has_fam lstm; then
    PREFIX="$CAL_PREFIX" BASE_PREFIX="$BASE_FOR_CAL" GPU_LIST="$GPUS_LSTM" RESUME=1 \
      BRANCHES="hybrid_lstm" \
      TRIALS_TOTAL="$TRIALS_TOTAL" SAMPLER_SEED="$SAMPLER_SEED" \
      DEV_SEEDS="$DEV_SEEDS" TUNE_HORIZON="$HORIZON" OUT="$OUT" LOGDIR="$LOGDIR" \
      bash run_tuning_parallel.sh
  fi
  ls -1 "$OUT"/best_${CAL_PREFIX}_hybrid_*_AB.json
  echo "[5d] The six selected configurations stay fixed from here on."
fi

# ---------------------------------------------------------------- Stage 3: held-out evaluation
if has_stage 3; then
  miss=""
  for br in cell_xgb perue_xgb cell_lstm perue_lstm; do
    [ -f "$OUT/best_${PREFIX}_${br}_AB.json" ] || miss="$miss $PREFIX/$br"
  done
  for br in hybrid_xgb hybrid_lstm; do
    [ -f "$OUT/best_${CAL_PREFIX}_${br}_AB.json" ] || miss="$miss $CAL_PREFIX/$br"
  done
  [ -z "$miss" ] || { echo "[5d] Stage 3 needs all six selected configurations; missing:$miss"; exit 1; }

  echo "[5d] Stage 3/3: held-out evaluation, one process per seed"
  todo=""
  for s in $MAIN_SEEDS; do
    if [[ -f "$OUT/final_test_summary.shard_${s}.json" && "${FORCE:-0}" != "1" ]]; then
      echo "     seed $s: per-seed file exists, skip"
    else
      todo="$todo $s"
    fi
  done
  echo "[5d] to run:${todo:- (none)}"

  read -r -a MG <<< "$MAIN_GPUS"
  run_shard () {                                  # $1=seed  $2=slot
    local sd="$1" gpu="${MG[$(( $2 % ${#MG[@]} ))]}"
    if CUDA_VISIBLE_DEVICES="$gpu" LTE_GPU_INDEX=0 \
        "$PY" -m lte_occupancy.experiments.tune_runner --final \
          --test-seeds "$sd" --horizon "$HORIZON" --modes A B --families xgb lstm \
          --study-prefix "$CAL_PREFIX" --base-study-prefix "$PREFIX" \
          --out "$OUT" --out-tag "$sd" \
          > "$LOGDIR/final_seed_${sd}.log" 2>&1
    then
      echo "[5d] seed $sd done [gpu $gpu] -> final_test_summary.shard_${sd}.json"
    else
      echo "[5d] !! seed $sd failed [gpu $gpu], see $LOGDIR/final_seed_${sd}.log" >&2
      : > "$FAILDIR/$sd"
    fi
  }

  # at most MAIN_JOBS processes at a time
  FAILDIR="$(mktemp -d)"; trap 'rm -rf "$FAILDIR"' EXIT
  fifo="$(mktemp -u)"; mkfifo "$fifo"; exec 8<>"$fifo"; rm -f "$fifo"
  for ((i = 0; i < MAIN_JOBS; i++)); do echo "$i" >&8; done
  for s in $todo; do
    read -r -u 8 slot
    echo "[5d] -> seed $s (slot $slot)"
    { run_shard "$s" "$slot"; echo "$slot" >&8; } &
  done
  wait
  exec 8>&-

  nf=$(find "$FAILDIR" -type f | wc -l)
  [ "$nf" -eq 0 ] || { echo "[5d] $nf seed(s) failed; not merging."; exit 1; }
  for s in $MAIN_SEEDS; do
    [ -f "$OUT/final_test_summary.shard_${s}.json" ] || {
      echo "[5d] per-seed file of seed $s is missing; not merging."; exit 1; }
  done

  # The merge takes the seeds and the trace length from the per-seed files.
  "$PY" -m lte_occupancy.experiments.tune_runner --final --merge-shards \
    --study-prefix "$CAL_PREFIX" --base-study-prefix "$PREFIX" --out "$OUT" \
    2>&1 | tee "$LOGDIR/final_merge.log"
  echo "[5d] held-out summary: $OUT/final_test_summary.json"
fi

cat <<NEXT

[5d] done. Evaluation under varying conditions, with the same selected configurations:
       PARAMS_DIR=$OUT PREFIX=$CAL_PREFIX BASE_PREFIX=$PREFIX \\
       CONFIRM=1 nohup bash run_robustness5d_controlled_seeds.sh > robust5d.out 2>&1 &
NEXT
