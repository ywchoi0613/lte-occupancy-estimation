#!/usr/bin/env bash
# run_robustness5d_controlled_seeds.sh: evaluation under varying conditions (Tables S7-S14
# of the Supplemental Information and the figures on conditions, cell scale and
# over-the-air impairments).
#
# One unit of work is one (condition, seed). The hyperparameters are the selected
# configurations of the search and stay fixed; every unit simulates its condition and fits
# the models on the first 80% of its own trace. The reported evaluation uses Cell-XGB,
# PerUE-XGB and Hybrid-XGB (FAMILIES=xgb) with seeds 101-105 and five-day traces.
#
# Each condition changes one simulation factor, or the predefined combination of a joint
# site profile, against the default setting. The impairment conditions change one
# observation parameter and are run in the over-the-air view only, and the default setting
# is run once more in that view only (main_bonly) as their reference.
#
#   bash run_robustness5d_controlled_seeds.sh                       # print the plan
#   PARAMS_DIR=tune_out_s3c5 PREFIX=s3c5_cal BASE_PREFIX=s3c5 \
#     CONFIRM=1 nohup bash run_robustness5d_controlled_seeds.sh > robust5d.out 2>&1 &
#
#   AXES="scale mix"          only these condition groups
#   SCENARIOS="scale_tiny"    only these conditions
#   SEEDS="101 102 103"       other seeds
#   RESUME=0                  run again units that are already complete (default: skip them)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

export LTE_XGB_JOBS="${LTE_XGB_JOBS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

PY=${PY:-python}
PARAMS_DIR="${PARAMS_DIR:-tune_out_s3c5}"
PREFIX="${PREFIX:-s3c5_cal}"
BASE_PREFIX="${BASE_PREFIX:-s3c5}"
TRAIN_RATIO="${TRAIN_RATIO:-0.8}"
FAMILIES="${FAMILIES:-xgb}"
SEEDS="${SEEDS:-101 102 103 104 105}"
HORIZON="${HORIZON:-432000}"                  # five recorded days
OUT_PREFIX="${OUT_PREFIX:-robust_${PREFIX}}"
GPU_LIST="${GPU_LIST:-0 1 2 3}"
LOGDIR="${LOGDIR:-logs_robust_${PREFIX}_5d}"
RESUME="${RESUME:-1}"

# Concurrent units. The limit is host memory; the defaults are for the 188-GB workstation
# of the paper and the XGB family.
if [[ "$FAMILIES" == "xgb" ]]; then
  JOBS_AB="${JOBS_AB:-3}"; JOBS_B="${JOBS_B:-4}"
else
  JOBS_AB="${JOBS_AB:-2}"; JOBS_B="${JOBS_B:-3}"
fi

read -r -a GPUS <<< "$GPU_LIST"
read -r -a SEED_ARR <<< "$SEEDS"
mkdir -p "$LOGDIR"

# =======================================================================================
# Conditions:  name | group | views | RRC timer (s) | variables to unset | variables to set
#
#   timer   passed to the runner as --timer
#   unset   variables removed from the default setting below, so that the configuration
#           derives them: a joint site profile sets its own service mixture, and a cell
#           scale sets its own resident count
# =======================================================================================
ALL=(
  # default setting
  "main|default|A B|10|-|-"
  "main_bonly|default|B|10|-|-"

  # arrival profile only (Table S7)
  "arr_resident|arrival|A B|10|-|LTE_ARRIVAL_PROFILE=resident"
  "arr_office|arrival|A B|10|-|LTE_ARRIVAL_PROFILE=office"
  "arr_transport|arrival|A B|10|-|LTE_ARRIVAL_PROFILE=transport"

  # joint site profile: arrival profile, dwell-class proportions and service mixture;
  # the office profile also changes the usage-class proportions (Table S8)
  "site_resident|site|A B|10|LTE_SERVICE_MIX|LTE_ARRIVAL_PROFILE=resident LTE_SITE_COMPOSITION=1"
  "site_office|site|A B|10|LTE_SERVICE_MIX|LTE_ARRIVAL_PROFILE=office LTE_SITE_COMPOSITION=1"
  "site_transport|site|A B|10|LTE_SERVICE_MIX|LTE_ARRIVAL_PROFILE=transport LTE_SITE_COMPOSITION=1"

  # cell scale; Large is the default setting (Table S9)
  "scale_tiny|scale|A B|10|LTE_N_RESIDENTS|LTE_SCALE_PROFILE=tiny"
  "scale_small|scale|A B|10|LTE_N_RESIDENTS|LTE_SCALE_PROFILE=small"
  "scale_medium|scale|A B|10|LTE_N_RESIDENTS|LTE_SCALE_PROFILE=medium"
  "scale_xlarge|scale|A B|10|LTE_N_RESIDENTS|LTE_SCALE_PROFILE=xlarge"

  # service mixture (Table S10)
  "mix_voice_heavy|mix|A B|10|-|LTE_SERVICE_MIX=voice_heavy"
  "mix_streaming_heavy|mix|A B|10|-|LTE_SERVICE_MIX=streaming_heavy"
  "mix_browsing_heavy|mix|A B|10|-|LTE_SERVICE_MIX=browsing_heavy"

  # RRC inactivity timer; 10 s is the default setting (Table S11)
  "timer_5|timer|A B|5|-|-"
  "timer_15|timer|A B|15|-|-"
  "timer_30|timer|A B|30|-|-"

  # over-the-air impairments, one parameter at a time, over-the-air view only (Table S14)
  "noise_drx_000|impairment|B|10|-|LTE_DRX_MISS=0.00"
  "noise_drx_010|impairment|B|10|-|LTE_DRX_MISS=0.10"
  "noise_drx_020|impairment|B|10|-|LTE_DRX_MISS=0.20"
  "noise_relfn_000|impairment|B|10|-|LTE_RELEASE_FN=0.00"
  "noise_relfn_010|impairment|B|10|-|LTE_RELEASE_FN=0.10"
  "noise_relfn_020|impairment|B|10|-|LTE_RELEASE_FN=0.20"
  "noise_relfp_0000|impairment|B|10|-|LTE_RELEASE_FP=0.000"
  "noise_relfp_0005|impairment|B|10|-|LTE_RELEASE_FP=0.005"
  "noise_relfp_0010|impairment|B|10|-|LTE_RELEASE_FP=0.010"
  "noise_reldelay_00|impairment|B|10|-|LTE_RELEASE_DELAY=0.0"
  "noise_reldelay_30|impairment|B|10|-|LTE_RELEASE_DELAY=3.0"
  "noise_reldelay_50|impairment|B|10|-|LTE_RELEASE_DELAY=5.0"

  # dwell-time scale; the base arrival rate is recalculated for the target population (Table S12)
  "dwell_scale_05|dwell|A B|10|-|LTE_DWELL_SCALE=0.5"
  "dwell_scale_20|dwell|A B|10|-|LTE_DWELL_SCALE=2.0"

  # dwell composition: transient, regular, stationary (Table S12)
  "dwellmix_transient_heavy|dwellmix|A B|10|-|LTE_DWELL_MIX=0.60,0.30,0.10"
  "dwellmix_stationary_heavy|dwellmix|A B|10|-|LTE_DWELL_MIX=0.10,0.30,0.60"
  "dwellmix_homogeneous|dwellmix|A B|10|-|LTE_DWELL_MIX=0.3333,0.3333,0.3334"

  # usage intensity: low, medium, high (Table S13)
  "usagemix_low_heavy|usagemix|A B|10|-|LTE_USAGE_MIX=0.60,0.30,0.10"
  "usagemix_high_heavy|usagemix|A B|10|-|LTE_USAGE_MIX=0.15,0.25,0.60"
  "usagemix_homogeneous|usagemix|A B|10|-|LTE_USAGE_MIX=0.3333,0.3333,0.3334"

  # resident population at a fixed target population (Table S13)
  "resident_15|resident|A B|10|-|LTE_N_RESIDENTS=15"
  "resident_60|resident|A B|10|-|LTE_N_RESIDENTS=60"

  # background-reconnection composition (Table S13)
  "bg_chatty_heavy|bg|A B|10|-|LTE_BG_MIX=chatty_heavy"
  "bg_quiet_heavy|bg|A B|10|-|LTE_BG_MIX=quiet_heavy"
)

# ------------------------------------------------------------------ subset selection
pick=()
if [ -n "${SCENARIOS:-}" ]; then
  for want in $SCENARIOS; do
    hit=""
    for s in "${ALL[@]}"; do
      IFS='|' read -r n _ <<< "$s"
      [ "$n" = "$want" ] && { pick+=("$s"); hit=1; break; }
    done
    [ -n "$hit" ] || { echo "unknown condition '$want'" >&2; exit 1; }
  done
elif [ -n "${AXES:-}" ]; then
  for s in "${ALL[@]}"; do
    IFS='|' read -r _ ax _ <<< "$s"
    for want in $AXES; do [ "$ax" = "$want" ] && { pick+=("$s"); break; }; done
  done
  [ "${#pick[@]}" -gt 0 ] || { echo "no condition matched AXES='$AXES'" >&2; exit 1; }
else
  pick=("${ALL[@]}")
fi

# ------------------------------------------------------------------ checks before the run
problems=()
want_branches="cell_xgb perue_xgb hybrid_xgb"
[[ "$FAMILIES" == *lstm* ]] && want_branches="$want_branches cell_lstm perue_lstm hybrid_lstm"
for br in $want_branches; do
  case "$br" in hybrid_*) pre="$PREFIX";; *) pre="$BASE_PREFIX";; esac
  [ -f "$PARAMS_DIR/best_${pre}_${br}_AB.json" ] || \
    problems+=("missing $PARAMS_DIR/best_${pre}_${br}_AB.json")
done

# ------------------------------------------------------------------ units
units_ab=(); units_b=(); skipped=0
for s in "${pick[@]}"; do
  IFS='|' read -r name axis modes timer unsetv envs <<< "$s"
  for seed in "${SEED_ARR[@]}"; do
    out="${OUT_PREFIX}_${name}__s${seed}"
    # UNIT_DONE is written by this script after the runner has exited without error, so an
    # interrupted unit does not have it.
    if [ "$RESUME" = "1" ] && [ -f "$out/UNIT_DONE" ]; then skipped=$((skipped+1)); continue; fi
    rec="${name}|${modes}|${timer}|${unsetv}|${envs}|${seed}"
    if [ "$modes" = "B" ]; then units_b+=("$rec"); else units_ab+=("$rec"); fi
  done
done

cat <<PLAN
=== evaluation under varying conditions
    conditions            ${#pick[@]}   seeds '$SEEDS'   $HORIZON recorded slots
    two-view units        ${#units_ab[@]}   ($JOBS_AB at a time)
    over-the-air units    ${#units_b[@]}   ($JOBS_B at a time)
    already complete      $skipped   (RESUME=$RESUME)
    families              $FAMILIES
    selected configurations  $PARAMS_DIR   branch studies=$BASE_PREFIX   fusion stage=$PREFIX
    gpus                  '$GPU_LIST'
    out                   ${OUT_PREFIX}_<condition>__s<seed>/  -> merged into ${OUT_PREFIX}_<condition>/
PLAN

if [ "${#problems[@]}" -gt 0 ]; then
  echo "--- problems (${#problems[@]}):"
  printf '      %s\n' "${problems[@]}"
fi

if [[ "${CONFIRM:-0}" != "1" ]]; then
  echo "=== plan only. Set CONFIRM=1 to run."
  exit 0
fi
[ "${#problems[@]}" -eq 0 ] || { echo "=== not running with the problems above." >&2; exit 1; }

FAILDIR="$(mktemp -d)"; trap 'rm -rf "$FAILDIR"' EXIT

run_unit () {                       # $1=record  $2=slot
  local rec="$1" slot="$2"
  IFS='|' read -r name modes timer unsetv envs seed <<< "$rec"
  local out="${OUT_PREFIX}_${name}__s${seed}"
  local gpu="${GPUS[$(( slot % ${#GPUS[@]} ))]}"

  # A directory without UNIT_DONE is left from an interrupted attempt. The runner refuses a
  # non-empty output directory, so it is removed.
  if [ -d "$out" ] && [ ! -f "$out/UNIT_DONE" ]; then
    echo "     (removing interrupted attempt: $out)"
    rm -rf "$out"
  fi

  # Every unit starts from the default setting and then changes its own variables, so that
  # nothing inherited from the calling shell adds a second change.
  local reset=(
    LTE_ARRIVAL_PROFILE=comprehensive
    LTE_SITE_COMPOSITION=0
    LTE_SCALE_PROFILE=large
    LTE_SERVICE_MIX=balanced
    LTE_DRX_MISS=0.05
    LTE_RELEASE_FN=0.05
    LTE_RELEASE_FP=0.02
    LTE_RELEASE_DELAY=1.5
    LTE_DWELL_SCALE=1.0
    LTE_DWELL_MIX=
    LTE_USAGE_MIX=
    LTE_N_RESIDENTS=30
    LTE_BG_MIX=balanced
    LTE_TOTAL_DAYS=5
    LTE_WARMUP_DAYS=1
  )
  # `env -u VAR VAR=value` sets VAR again after removing it, so a variable that a condition
  # unsets is also taken out of the default list.
  local unset_args=() keep=() kv var u drop
  if [ "$unsetv" != "-" ]; then
    for u in $unsetv; do unset_args+=(-u "$u"); done
  fi
  for kv in "${reset[@]}"; do
    var="${kv%%=*}"; drop=""
    if [ "$unsetv" != "-" ]; then
      for u in $unsetv; do [ "$u" = "$var" ] && { drop=1; break; }; done
    fi
    [ -n "$drop" ] || keep+=("$kv")
  done
  local extra=(); [ "$envs" != "-" ] && read -r -a extra <<< "$envs"

  if env "${unset_args[@]}" "${keep[@]}" "${extra[@]}" \
      CUDA_VISIBLE_DEVICES="$gpu" LTE_GPU_INDEX=0 LTE_TOTAL_TIME="$HORIZON" \
      "$PY" -u -m lte_occupancy.experiments.runner \
        --params-dir "$PARAMS_DIR" --study-prefix "$PREFIX" \
        --base-study-prefix "$BASE_PREFIX" --train-ratio "$TRAIN_RATIO" \
        --families $FAMILIES --modes $modes --timer "$timer" \
        --seeds "$seed" --out "$out" \
        > "$LOGDIR/${name}__s${seed}.log" 2>&1
  then
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$out/UNIT_DONE"
    echo "     done: ${name} seed ${seed}  [gpu ${gpu}]"
  else
    echo "!! failed: ${name} seed ${seed}  (see $LOGDIR/${name}__s${seed}.log)" >&2
    : > "$FAILDIR/${name}__s${seed}"
  fi
}

# The two-view units and the over-the-air units run as two phases, each with its own
# number of concurrent processes.
run_phase () {                      # $1=label  $2=jobs  $3.. = records
  local label="$1" jobs="$2"; shift 2
  [ "$#" -gt 0 ] || { echo "=== $label: nothing to do"; return 0; }
  echo "=== $label: $# unit(s), $jobs at a time"
  local fifo; fifo="$(mktemp -u)"; mkfifo "$fifo"; exec 9<>"$fifo"; rm -f "$fifo"
  local i
  for ((i = 0; i < jobs; i++)); do echo "$i" >&9; done
  for rec in "$@"; do
    IFS='|' read -r n _m _t _u _e sd <<< "$rec"
    read -r -u 9 slot
    echo "  -> [$n seed $sd] slot $slot"
    { run_unit "$rec" "$slot"; echo "$slot" >&9; } &
  done
  wait
  exec 9>&-
}

run_phase "two-view units" "$JOBS_AB" ${units_ab+"${units_ab[@]}"}
run_phase "over-the-air units" "$JOBS_B" ${units_b+"${units_b[@]}"}

nfail=$(find "$FAILDIR" -type f | wc -l)
[ "$nfail" -eq 0 ] || { echo "ABORT: $nfail unit(s) failed; nothing merged." >&2
                        echo "Run again with RESUME=1; complete units are skipped." >&2
                        exit 1; }

# ------------------------------------------------------------------ merge
names=""
for s in "${pick[@]}"; do IFS='|' read -r n _ <<< "$s"; names="$names $n"; done
echo
echo "=== merging the per-seed directories into ${OUT_PREFIX}_<condition>/"
"$PY" merge_robust_shards.py --prefix "$OUT_PREFIX" --scenarios "$names" --seeds "$SEEDS"

cat <<NEXT

=== done. Build the tables:
    python make_robust5d_tables.py --prefix ${OUT_PREFIX} \\
      --params-dir ${PARAMS_DIR} --seeds "$SEEDS" --out paper_tables_${PREFIX}
NEXT
