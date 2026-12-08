#!/usr/bin/env bash
# run_tuning_parallel.sh: hyperparameter studies of the given branches, one study after
# another, each with several worker processes that share one Optuna journal.
#
# One worker runs per entry of GPU_LIST. A worker of an LSTM study uses that GPU; the XGB
# studies run on the CPU. Every worker adds ceil(TRIALS_TOTAL / workers) trials and adds
# its index to the sampler seed. The selected configuration of a study is written to
# $OUT/best_<PREFIX>_<branch>_AB.json and the record of every worker to run_meta_*.json.
#
# The four cell-level and per-UE branches come first. The two fusion-stage studies read
# their selected configurations, so they run afterwards under their own prefix:
#
#   BRANCHES="cell_xgb perue_xgb cell_lstm perue_lstm" PREFIX=s3c5 bash run_tuning_parallel.sh
#   BRANCHES="hybrid_xgb hybrid_lstm" PREFIX=s3c5_cal BASE_PREFIX=s3c5 bash run_tuning_parallel.sh
#
# run_paper5d_controlled.sh calls this script with the settings of the paper.
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export LTE_XGB_JOBS="${LTE_XGB_JOBS:-4}"     # n_jobs of the XGB models during the search

PY="${PY:-python}"
PREFIX="${PREFIX:-s3c5}"                      # prefix of the studies of this run
BASE_PREFIX="${BASE_PREFIX:-}"               # prefix of the branch studies a fusion stage reads
# the fusion-stage files go into the directory that holds the branch files
OUT="${OUT:-tune_out_${BASE_PREFIX:-$PREFIX}}"
STORAGE="${STORAGE:-journal:tune_${PREFIX}.journal}"
BRANCHES="${BRANCHES:-cell_xgb perue_xgb cell_lstm perue_lstm}"
DEV_SEEDS="${DEV_SEEDS:-7 13 42}"
TUNE_HORIZON="${TUNE_HORIZON:-432000}"       # five recorded days
TRIALS_TOTAL="${TRIALS_TOTAL:-48}"           # per study, summed over its workers
SAMPLER_SEED="${SAMPLER_SEED:-42}"
GPUS=(${GPU_LIST:-0 1 2 3})
NWORKERS=${#GPUS[@]}
PER=$(( (TRIALS_TOTAL + NWORKERS - 1) / NWORKERS ))
LOGDIR="${LOGDIR:-logs_tune_${PREFIX}}"
mkdir -p "$LOGDIR" "$OUT"

# An existing journal is reopened only on request: a second run would add trials to
# studies that already have their trials.
RESUME="${RESUME:-0}"
JOURNAL_PATH="${STORAGE#journal:}"
if [ "$RESUME" != "1" ] && [ "$JOURNAL_PATH" != "$STORAGE" ] && [ -e "$JOURNAL_PATH" ]; then
  echo "Journal '$JOURNAL_PATH' already exists. Use RESUME=1 to continue, or a new PREFIX." >&2
  exit 1
fi

tune () {                                    # $1 = branch
  local branch="$1"
  echo "=== [$branch] ${TRIALS_TOTAL} trials over ${NWORKERS} workers"
  local pids=() idx=0 gpu
  for gpu in "${GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="$gpu" LTE_GPU_INDEX=0 \
      "$PY" -m lte_occupancy.experiments.tune_runner \
        --branch "$branch" --trials "$PER" \
        --dev-seeds $DEV_SEEDS --horizon "$TUNE_HORIZON" \
        --storage "$STORAGE" --study-prefix "$PREFIX" --out "$OUT" \
        ${BASE_PREFIX:+--base-study-prefix "$BASE_PREFIX"} \
        --sampler-seed "$SAMPLER_SEED" --worker-index "$idx" --workers "$NWORKERS" \
        > "$LOGDIR/${branch}_gpu${gpu}.log" 2>&1 &
    pids+=("$!")
    idx=$((idx + 1))
  done
  local rc=0 i
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "!! [$branch] worker on GPU ${GPUS[$i]} failed (see $LOGDIR/${branch}_gpu${GPUS[$i]}.log)" >&2
      rc=1
    fi
  done
  [ "$rc" -eq 0 ] || { echo "ABORT: a worker of $branch failed" >&2; exit 1; }
  echo "    [$branch] done"
}

for br in $BRANCHES; do
  tune "$br"
done

echo "=== done: selected configurations and run_meta_*.json are in $OUT/"
