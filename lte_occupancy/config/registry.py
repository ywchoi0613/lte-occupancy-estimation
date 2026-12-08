"""
config/registry.py: writes parameter_registry.csv.

One row per configuration value with its unit, its source or basis as given in the paper,
a short description and the environment variable or option that changes it. Nested
settings are flattened to one row per leaf. experiments/runner.py writes this file into
every run directory for the configuration that run used. The source column describes the
default value, also in the file of a run whose condition changes that value.

    python -m lte_occupancy.config.registry          # default configuration, package root
    python -m lte_occupancy.config.registry --out path/to/parameter_registry.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

from .defaults import build_config

SIM = "simulation setting"
OBS = "observation-model setting"
EST = "estimator setting"

# (dotted name under ExperimentConfig, unit, source or basis, description, varied by)
_META = [
    # ---- population and horizon ----
    ("scale_profile", "-", SIM,
     "cell scale: tiny, small, medium, large or xlarge", "LTE_SCALE_PROFILE"),
    ("simulation.time.slot_duration_s", "s", SIM,
     "duration of one slot", "-"),
    ("simulation.time.total_slots", "slots", SIM,
     "recorded length; five days are 432,000 slots", "LTE_TOTAL_DAYS, LTE_TOTAL_TIME"),
    ("simulation.time.warmup_slots", "slots", SIM,
     "warm-up simulated before recording starts; one day", "LTE_WARMUP_DAYS, LTE_WARMUP_SLOTS"),
    ("simulation.topology.initial_nonresident_ues", "UEs", SIM,
     "non-resident UEs at initialization: rounded product of lambda_0 and sum_j pi_j mu_j",
     "LTE_SCALE_PROFILE, LTE_N_RESIDENTS"),
    ("simulation.topology.resident_ues", "UEs", SIM,
     "N_resident, UEs that remain in the cell throughout the simulation",
     "LTE_SCALE_PROFILE, LTE_N_RESIDENTS"),
    # ---- arrivals ----
    ("simulation.arrival.base_rate", "UE/s", "population-scale equation",
     "lambda_0 = (N_target - N_resident) / sum_j pi_j mu_j",
     "LTE_SCALE_PROFILE, LTE_N_RESIDENTS, LTE_DWELL_SCALE, LTE_DWELL_MIX, LTE_SITE_COMPOSITION"),
    ("simulation.arrival.profile", "-",
     "peak-to-valley ratio informed by Wang et al. (2015); peak times of the comprehensive "
     "profile specified for simulation",
     "daily arrival profile rho_l", "LTE_ARRIVAL_PROFILE"),
    ("simulation.arrival.diurnal_period_slots", "slots", SIM,
     "T_day, period of the arrival profile and of the time-of-day features", "-"),
    ("simulation.arrival.day_scale_range", "-", SIM,
     "daily scale factor s_d ~ U(low, high)", "-"),
    ("simulation.arrival.day_scale_buffer_days", "days", SIM,
     "daily scale factors drawn beyond the simulated days", "-"),
    ("simulation.arrival.bursts_per_day", "count", SIM,
     "additive arrival bursts b(t) per recorded day, start time sampled uniformly", "-"),
    ("simulation.arrival.burst_amp_rel", "x lambda_0", SIM,
     "amplitude of an arrival burst", "-"),
    ("simulation.arrival.burst_duration_s", "s", SIM,
     "burst duration N(mean, std), at least 10 s", "-"),
    ("simulation.arrival.global_event_prob", "prob/slot", SIM,
     "probability of a temporary service-demand event", "-"),
    ("simulation.arrival.global_event_access_boost", "x", SIM,
     "service-demand multiplier g(t) during that event", "-"),
    # ---- dwell ----
    ("simulation.mobility.dwell_classes", "-", SIM,
     "dwell classes: proportion pi_j and exponential mean parameter mu_j",
     "LTE_DWELL_MIX, LTE_DWELL_SCALE, LTE_SITE_COMPOSITION"),
    ("simulation.mobility.min_dwell_slots", "slots", SIM,
     "minimum dwell time", "-"),
    ("simulation.mobility.resident_exit_pad_slots", "slots", SIM,
     "resident UEs get a departure slot this far past the end of the simulation", "-"),
    # ---- UE behavior ----
    ("simulation.traffic.usage_intensity", "-",
     "proportions: simulation setting; q_k informed by Falaki et al. (2010) and Hintze et al. (2014)",
     "usage classes: proportion, q_k / sum_u h(u) and daily session-rate parameter q_k",
     "LTE_USAGE_MIX, LTE_SITE_COMPOSITION"),
    ("simulation.traffic.service_types", "-",
     "simulation setting; streaming behavior informed by Rao et al. (2011)",
     "service types: session proportion, active-traffic duration, burst duration and "
     "service-idle interval", "LTE_SERVICE_MIX, LTE_SITE_COMPOSITION"),
    ("simulation.traffic.service_mix_name", "-", SIM,
     "name of the service mixture", "LTE_SERVICE_MIX, LTE_SITE_COMPOSITION"),
    ("simulation.traffic.min_service_duration_slots", "slots", SIM,
     "minimum active-traffic duration of a new service", "-"),
    ("simulation.traffic.activity_factor", "-", "informed by Falaki et al. (2010)",
     "hourly activity factor h(t), hours 00 to 23", "-"),
    # ---- RRC and signaling ----
    ("simulation.rrc.inactivity_timer_s", "s", "default of 10 s: Huang et al. (2013)",
     "RRC inactivity timer", "--timer"),
    ("simulation.rrc.detach_on_exit_prob", "prob", SIM,
     "probability of a Detach Request at physical departure", "-"),
    ("simulation.rrc.meas_report_prob_per_slot", "prob/slot", SIM,
     "MeasurementReport probability per connected UE per slot", "-"),
    ("simulation.rrc.nas_ul_on_attach", "count", SIM,
     "uplink NAS-transport count per attach", "-"),
    ("simulation.rrc.nas_dl_on_attach", "count", SIM,
     "downlink NAS-transport count per attach", "-"),
    # ---- paging ----
    ("simulation.paging.f_mt_base", "prob", SIM,
     "base probability that a scheduled background reconnection is paged, times eta_k", "-"),
    ("simulation.paging.p_engage", "prob",
     "simulation setting; behavior informed by Pielot et al. (2014)",
     "probability of a non-voice service after an answered background page", "-"),
    ("simulation.paging.mt_voice_per_day", "calls/day", SIM,
     "nominal incoming voice calls per day, times eta_k and modulated by h(t)", "-"),
    ("simulation.paging.response_prob", "prob", SIM,
     "response probability per paging transmission", "-"),
    ("simulation.paging.page_retry_max", "count", SIM,
     "paging transmissions per trigger", "-"),
    ("simulation.paging.intensity_factor", "x", SIM,
     "usage-class factor eta_k", "-"),
    # ---- background reconnections ----
    ("simulation.background.empirical_idle_gap_file", "file", "testbed measurements",
     "empirical idle-gap pools, sampled with replacement and converted to integer slots", "-"),
    ("simulation.background.device_bg_class", "-",
     "default proportions: testbed measurements; background activity duration: "
     "simulation setting",
     "background-reconnection classes: proportion and N(mean, std) of the background "
     "activity duration", "LTE_BG_MIX"),
    # ---- random access ----
    ("simulation.rach.n_preambles", "count", "based on 3GPP TS 36.321 and TR 37.868",
     "contention preambles per access opportunity", "-"),
    ("simulation.rach.raos_per_slot", "count", "based on 3GPP TS 36.321 and TR 37.868",
     "access opportunities per slot", "-"),
    ("simulation.rach.preamble_trans_max", "count", "based on 3GPP TS 36.321 and TR 37.868",
     "random-access attempts per slot", "-"),
    ("simulation.gc_interval_slots", "slots", SIM,
     "interval at which departed UEs are dropped from the simulator's UE list", "-"),
    # ---- observation views ----
    ("observation.mode_a_features", "columns", "Table S1",
     "raw aggregate inputs of the network-side view, in input order", "-"),
    ("observation.mode_b_features", "columns", "Table S1",
     "raw aggregate inputs of the over-the-air view, in input order", "-"),
    ("observation.drx_miss_prob", "prob", OBS,
     "C-DRX miss probability per connected UE per slot", "LTE_DRX_MISS"),
    ("observation.release_inference.mean_delay_s", "s", OBS,
     "mean of the release-detection delay", "LTE_RELEASE_DELAY"),
    ("observation.release_inference.delay_std_s", "s", OBS,
     "standard deviation of the release-detection delay", "-"),
    ("observation.release_inference.false_negative_prob", "prob", OBS,
     "release FN probability per actual aggregate release event", "LTE_RELEASE_FN"),
    ("observation.release_inference.false_positive_rate", "per connected UE", OBS,
     "release FP rate: coefficient of N_connected(t) in the Poisson mean", "LTE_RELEASE_FP"),
    # ---- feature construction and estimation ----
    ("simulation.time.rolling_windows", "slots", EST,
     "trailing-statistics windows of Cell-XGB", "-"),
    ("features.ewma_alphas", "-", EST,
     "EWMA coefficients of Cell-XGB", "-"),
    ("features.lag_offsets", "slots", EST,
     "lag offsets of the lagged-interaction features", "-"),
    ("features.surge_window", "slots", EST,
     "surge history window", "-"),
    ("features.surge_percentile", "-", EST,
     "surge threshold: percentile of training z-scores", "-"),
    ("features.release_spike_percentile", "-", EST,
     "release-spike threshold: percentile of training release counts", "-"),
    ("features.turnover_windows", "slots", EST,
     "connection-turnover windows", "-"),
    ("features.flow_cumulative_window", "slots", EST,
     "cumulative-flow window", "-"),
    ("features.paging_windows", "slots", EST,
     "paging-response windows", "-"),
    ("model.per_ue.prune_elapsed", "slots", EST,
     "observation timeout for disconnected UE tracks", "-"),
    ("model.per_ue.subsample", "slots", EST,
     "per-UE sampling interval", "-"),
]

# units of the values inside nested settings, by the last part of their name
_LEAF_UNITS = {
    "weight": "proportion", "mean_dwell": "slots",
    "access_prob": "prob/slot", "sessions_per_day_target": "sessions/day",
    "duration_mean": "s", "duration_std": "s", "burst_len_mean": "s", "burst_len_std": "s",
    "idle_len_mean": "s", "multi_rrc": "-",
    "bg_burst_mean": "slots", "bg_burst_std": "slots",
}

FIELDS = ["parameter", "value", "unit", "source", "description", "varied_by"]


def _get(cfg, dotted):
    obj = cfg
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def _flatten(name, val):
    """Yield (leaf name, value as text), descending into dicts."""
    if isinstance(val, dict):
        for k, v in val.items():
            yield from _flatten(f"{name}.{k}", v)
    elif isinstance(val, (tuple, list)):
        yield name, "; ".join(str(x) for x in val)
    else:
        yield name, str(val)


def make_rows(cfg):
    rows = []
    for name, unit, source, description, varied_by in _META:
        val = _get(cfg, name)
        # the file is recorded by its path inside the repository
        if name.endswith("empirical_idle_gap_file"):
            val = f"lte_occupancy/{Path(str(val)).name}"
        for leaf_name, leaf_val in _flatten(name, val):
            leaf_unit = unit if leaf_name == name else _LEAF_UNITS.get(
                leaf_name.rsplit(".", 1)[-1], unit)
            rows.append({"parameter": leaf_name, "value": leaf_val, "unit": leaf_unit,
                         "source": source, "description": description,
                         "varied_by": varied_by})
    return rows


def write_registry_csv(cfg=None, path: str = None):
    """Write the registry of one configuration. Returns (path, number of rows)."""
    if cfg is None:
        cfg = build_config()
    rows = make_rows(cfg)
    if path is None:
        path = str(Path(__file__).resolve().parent.parent / "parameter_registry.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path, len(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="write the parameter registry")
    ap.add_argument("--out", default=None, help="output path (default: package root)")
    a = ap.parse_args()
    p, n = write_registry_csv(path=a.out)
    print(f"wrote {n} rows -> {p}")
