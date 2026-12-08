# Cell occupancy estimation from per-device and aggregate cellular control-plane observations

Code for the paper of the same name. It estimates the number of UEs physically present in
a single LTE cell (`n_present`), including the UEs in RRC IDLE, from control-plane
observations.

A UE returns to RRC IDLE when its data activity ends and the inactivity timer expires,
even if it stays where it is, so the connected-UE count leaves out the idle UEs that are
still in the cell. The estimators here use aggregate cell activity and the connection
history of each observed UE to estimate the whole population.

The same simulated events are observed in two views:

- the network-side view (`A` in the code), with the logs of the serving eNB and MME:
  21 raw aggregate inputs and connection histories linked by persistent UE identities;
- the over-the-air view (`B`), a passive monitor inside the cell: 8 raw aggregate inputs,
  a connected-UE count subject to C-DRX misses, release times inferred with a detection
  delay, and an aggregate release count with false negatives and false positives.

Six estimators are evaluated in each view: `Cell_XGB` and `Cell_LSTM` use the aggregate
inputs, `PerUE_XGB` and `PerUE_LSTM` sum presence probabilities over per-UE tracks and
calibrate the sum with isotonic regression, and `Hybrid_XGB` and `Hybrid_LSTM` combine the
two estimates through a learned gate. The two views share the selected hyperparameters of
each estimator, and the models are fitted separately for each view.

Over ten held-out five-day traces with a mean cell occupancy of about 308 UEs, Hybrid-XGB
has a mean MAE of 5.00 ± 0.98 UEs in the network-side view and 5.05 ± 0.98 UEs in the
over-the-air view.

## Layout

```
lte_occupancy/
  config/         schema.py (configuration classes), defaults.py (default values and the
                  environment variables that select a condition), registry.py (writes
                  parameter_registry.csv), device.py
  simulation/     state.py, arrival_profiles.py, arrival.py, engine.py
                  the control-plane simulator: event counts and ground truth per slot
  observation/    mode_a.py (network-side view), mode_b.py (over-the-air view)
  features/       cell.py (Cell-XGB and Cell-LSTM inputs), per_ue.py (per-UE input)
  estimation/     per_ue.py (PerUE-XGB), fusion.py (calibration, OOF predictions, fusion
                  vector, gate, LSTM models)
  experiments/    tuning.py (datasets, branch models, search spaces), tune_runner.py
                  (hyperparameter search, held-out evaluation), training_tuned.py and
                  runner.py (evaluation under varying conditions)
  empirical_idle_gap.json    empirical idle-gap pools from the testbed measurements
  parameter_registry.csv     default parameter values with units and sources
tests/            simulator, observation model and estimator tests
```

`run_paper5d_controlled.sh`, `run_tuning_parallel.sh` and
`run_robustness5d_controlled_seeds.sh` run the experiments; `merge_robust_shards.py`,
`make_robust5d_tables.py`, `check_single_axis.py` and `count_trials.py` merge, tabulate
and check their outputs; `collect_figure_data.sh` and `collect_paper_bundle.sh` gather the
figure data and the archived experiment bundle.

The simulator reads the `idle_gap` pools of `empirical_idle_gap.json`. Every run of
`experiments/runner.py` writes the SHA-256 of that file to `environment.json`, together
with `resolved_config.json`, `parameter_registry.csv` and hashes of the simulated trace of
each seed.

## Reproducing the experiments

```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD:$PYTHONPATH"
python -m pytest

# Hyperparameter selection (development seeds 7, 13, 42) and held-out evaluation
# (seeds 101-110). Without CONFIRM=1 the script prints its plan and runs nothing.
bash run_paper5d_controlled.sh
CONFIRM=1 nohup bash run_paper5d_controlled.sh > paper5d.out 2>&1 &

# Evaluation under varying conditions with the selected hyperparameters:
# 42 run configurations, seeds 101-105, XGB family.
PARAMS_DIR=tune_out_s3c5 PREFIX=s3c5_cal BASE_PREFIX=s3c5 \
  CONFIRM=1 nohup bash run_robustness5d_controlled_seeds.sh > robust5d.out 2>&1 &

# Tables 1 and 2 and Tables S7-S14.
python make_robust5d_tables.py --prefix robust_s3c5_cal \
  --params-dir tune_out_s3c5 --seeds "101 102 103 104 105" --out paper_tables_s3c5_cal
```

The four cell-level and per-UE studies are stored under the prefix `s3c5` and the two
fusion-stage studies under `s3c5_cal`. Each study has 48 completed trials from a seeded
multivariate TPE sampler. Several worker processes share one Optuna journal, and the order
in which their trials finish is not fixed, so a repeated search does not reproduce the
trial sequence. The held-out evaluation and the evaluation under varying conditions read
the selected configurations, which the archived bundle contains.

`count_trials.py` prints the number of completed trials of every study in a journal. A
study that stopped early is continued with one worker and the number of missing trials:

```bash
RESUME=1 GPU_LIST=0 TRIALS_TOTAL=3 BRANCHES=cell_lstm PREFIX=s3c5 bash run_tuning_parallel.sh
```

Run it in a shell that has no `LTE_*` condition variables set. The values in
`config/defaults.py` are then the default setting, the one `run_paper5d_controlled.sh`
exports for the search.

The worker counts in the scripts are set for the workstation described in the paper
(20-core CPU, 188 GB RAM, four RTX 3090 GPUs). The XGB models run on the CPU and the LSTM
models on the GPUs.

## Conditions

A condition is selected through environment variables with the prefix `LTE_` and the
`--timer` option of `experiments/runner.py`; `config/defaults.py` lists them. The
experiment scripts clear every inherited `LTE_*` variable and set the default setting
before they apply the variables of a condition.

| Variable | Meaning | Default |
| --- | --- | --- |
| `LTE_ARRIVAL_PROFILE` | arrival profile: `comprehensive`, `resident`, `office`, `transport` | `comprehensive` |
| `LTE_SITE_COMPOSITION` | `1` = joint site profile of the arrival profile | `0` |
| `LTE_SCALE_PROFILE` | cell scale: `tiny`, `small`, `medium`, `large`, `xlarge` | `large` |
| `LTE_SERVICE_MIX` | `balanced`, `voice_heavy`, `streaming_heavy`, `browsing_heavy`, `extended` | `balanced` |
| `LTE_DWELL_SCALE` | multiplier of the mean dwell-time parameters | `1.0` |
| `LTE_DWELL_MIX` | transient, regular, stationary proportions | `0.20,0.50,0.30` |
| `LTE_USAGE_MIX` | low, medium, high usage proportions | `0.35,0.45,0.20` |
| `LTE_N_RESIDENTS` | resident UEs | 30 at the Large scale |
| `LTE_BG_MIX` | `balanced`, `chatty_heavy`, `quiet_heavy` | `balanced` |
| `LTE_DRX_MISS` | C-DRX miss probability | `0.05` |
| `LTE_RELEASE_DELAY` | mean release-detection delay in seconds | `1.5` |
| `LTE_RELEASE_FN` | aggregate release FN probability | `0.05` |
| `LTE_RELEASE_FP` | aggregate release FP rate | `0.02` |
| `LTE_TOTAL_DAYS`, `LTE_WARMUP_DAYS` | recorded days and warm-up days | `5`, `1` |

In the code the residential profile is named `resident`, the quiet background-reconnection
class `quiet_bg`, and the service mixture that includes messaging `extended`.

## Data availability

This repository holds the simulator, the six estimators and the experiment scripts. The
per-slot traces and estimates of the runs are not stored. The archived experiment bundle
holds the resolved configurations, parameter registries and hashes, the Optuna journals,
the per-seed hashes of the simulated traces, the ten-seed held-out results, the results
under varying conditions and the scripts that regenerate the tables. Its DOI is in the
Data Availability statement of the paper.

The estimators are evaluated on simulated data. The measurements from commercial handsets
on the srsRAN 4G testbed enter the simulator only through the empirical idle-gap pools.

## Citation

See `CITATION.cff`.

## License

Apache License 2.0; see `LICENSE` and `NOTICE`. The grant covers the code in this
repository. Third-party material keeps the terms of its original source.
