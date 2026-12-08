"""
config/defaults.py: default values of the simulation, observation and estimator settings.

The defaults are the comprehensive arrival profile at the Large cell scale, as listed in the
paper's tables of default simulation and observation parameters and of feature-construction
and estimation parameters. A condition of the evaluation under varying conditions is
selected through environment variables:

    LTE_ARRIVAL_PROFILE   comprehensive | resident | office | transport
    LTE_SITE_COMPOSITION  1 = joint site profile (the arrival profile also sets the dwell,
                          service and usage compositions)
    LTE_SCALE_PROFILE     tiny | small | medium | large | xlarge
    LTE_SERVICE_MIX       balanced | voice_heavy | streaming_heavy | browsing_heavy | extended
    LTE_DWELL_SCALE       multiplier of the mean dwell-time parameters
    LTE_DWELL_MIX         "transient,regular,stationary" proportions
    LTE_USAGE_MIX         "low,medium,high" proportions
    LTE_N_RESIDENTS       number of resident UEs
    LTE_BG_MIX            balanced | chatty_heavy | quiet_heavy
    LTE_DRX_MISS          C-DRX miss probability
    LTE_RELEASE_DELAY     mean release-detection delay in seconds
    LTE_RELEASE_FN        aggregate release FN probability
    LTE_RELEASE_FP        aggregate release FP rate
    LTE_TOTAL_DAYS, LTE_WARMUP_DAYS      recorded days and warm-up days
    LTE_TOTAL_TIME, LTE_WARMUP_SLOTS     the same in slots, for short runs and tests

The RRC inactivity timer is set with the --timer option of experiments/runner.py.

Sources of the values, as cited in the paper:
    Wang et al. (2015)     weekday peak-to-valley ratios and peak times of the arrival profiles
    Falaki et al. (2010)   range of daily interactions per user, lower usage at night
    Hintze et al. (2014)   average of 58 daily interactions
    Rao et al. (2011)      ON-OFF cycles of mobile video streaming, OFF periods up to 80 s
    Pielot et al. (2014)   interaction that follows a received notification
    Huang et al. (2013)    10-s RRC inactivity timer measured in a commercial LTE network
    3GPP TS 36.321, TR 37.868   random-access model
    srsRAN 4G testbed      empirical idle-gap pools and the 5:4:5 handset composition
The remaining values are simulation settings.
"""
from __future__ import annotations

import os
from pathlib import Path

from .schema import (
    TimeCfg, TopologyCfg, ArrivalCfg, MobilityCfg, TrafficCfg, RRCCfg, RACHCfg,
    PagingCfg, BackgroundCfg, ReleaseInferenceCfg, ObservationCfg, PerUeCfg, ModelCfg,
    FeatureCfg, SimConfig, ExperimentConfig,
)

_PKG_ROOT = Path(__file__).resolve().parent.parent   # .../lte_occupancy
DAY = 86_400

# Dwell classes: mean parameters mu_j of the exponential dwell-time distributions and the
# minimum dwell time, in seconds. The classes are the same for every site; a site profile
# changes only the proportions.
_DWELL_MEANS = {"transient": 300, "regular": 2_400, "stationary": 10_800}
_MIN_DWELL = 60

# Joint site profiles (Simulation construction section of the Supplemental Information).
# "comprehensive" holds the default compositions.
_SITE_DWELL_MIX = {
    "comprehensive": {"transient": 0.20, "regular": 0.50, "stationary": 0.30},
    "resident":      {"transient": 0.10, "regular": 0.35, "stationary": 0.55},
    "office":        {"transient": 0.15, "regular": 0.60, "stationary": 0.25},
    "transport":     {"transient": 0.60, "regular": 0.30, "stationary": 0.10},
}
_SITE_USAGE_MIX = {
    "comprehensive": {"low": 0.35, "medium": 0.45, "high": 0.20},
    "resident":      {"low": 0.35, "medium": 0.45, "high": 0.20},
    "office":        {"low": 0.25, "medium": 0.50, "high": 0.25},
    "transport":     {"low": 0.35, "medium": 0.45, "high": 0.20},
}
_SITE_SERVICE_MIX = {
    "comprehensive": "balanced",
    "resident": "streaming_heavy",
    "office": "browsing_heavy",
    "transport": "extended",          # the mixture that includes messaging
}

# Cell scales: target population N_target and resident UEs N_resident.
SCALE_PROFILES = {
    "tiny":   dict(n_target=45,   n_res=4),
    "small":  dict(n_target=85,   n_res=8),
    "medium": dict(n_target=160,  n_res=15),
    "large":  dict(n_target=320,  n_res=30),   # default
    "xlarge": dict(n_target=640,  n_res=60),
}

# Daily session-rate parameters q_k of the low-, medium- and high-usage classes.
_SESSIONS_PER_DAY = {"low": 15.0, "medium": 55.0, "high": 150.0}
# Hourly activity factor h(t), hours 00 to 23.
_ACTIVITY_FACTOR = (
    0.05, 0.05, 0.05, 0.05, 0.05, 0.05,   # 00-06 h
    0.30, 0.70,                            # 06-07 h, 07-08 h
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # 08-22 h
    0.70, 0.30,                            # 22-23 h, 23-24 h
)
# Sum of h(u) over the 86,400 slots of a day: the denominator of the user-initiated access
# probability (58,680).
_ACTIVE_SECONDS = sum(_ACTIVITY_FACTOR) * 3600.0


def _service_types(mix_name: str) -> dict:
    """Service types and one service mixture.

    Durations are in seconds. duration_mean/std are the normal parameters of the total
    active-traffic duration. A multi_rrc service is carried as several traffic bursts:
    burst_len_mean/std are the normal parameters of one burst and idle_len_mean is the mean
    parameter of the exponential service-idle interval between bursts. Voice uses one
    continuous activity period.
    """
    base = {
        "voice":     {"duration_mean": 120, "duration_std": 45, "multi_rrc": False},
        "streaming": {"duration_mean": 480, "duration_std": 240, "multi_rrc": True,
                      "burst_len_mean": 30, "burst_len_std": 8, "idle_len_mean": 40},
        "browsing":  {"duration_mean": 300, "duration_std": 150, "multi_rrc": True,
                      "burst_len_mean": 8, "burst_len_std": 3, "idle_len_mean": 30},
        "messaging": {"duration_mean": 180, "duration_std": 90, "multi_rrc": True,
                      "burst_len_mean": 6, "burst_len_std": 2, "idle_len_mean": 45},
    }
    mixes = {
        "balanced":        {"voice": 0.20, "streaming": 0.35, "browsing": 0.45, "messaging": 0.00},
        "voice_heavy":     {"voice": 0.50, "streaming": 0.25, "browsing": 0.25, "messaging": 0.00},
        "streaming_heavy": {"voice": 0.15, "streaming": 0.60, "browsing": 0.25, "messaging": 0.00},
        "browsing_heavy":  {"voice": 0.15, "streaming": 0.20, "browsing": 0.65, "messaging": 0.00},
        "extended":        {"voice": 0.15, "streaming": 0.25, "browsing": 0.35, "messaging": 0.25},
    }
    if mix_name not in mixes:
        raise ValueError(f"Unknown service mix: {mix_name!r}. Valid: {sorted(mixes)}")
    w = mixes[mix_name]
    return {name: {"weight": w[name], **base[name]} for name in base}


# Proportions of the chatty, moderate and quiet background-reconnection classes.
# "balanced" follows the 5:4:5 handset composition of the testbed measurements.
_BG_MIXES = {
    "balanced":     {"chatty": 0.36, "moderate": 0.29, "quiet_bg": 0.35},
    "chatty_heavy": {"chatty": 0.60, "moderate": 0.25, "quiet_bg": 0.15},
    "quiet_heavy":  {"chatty": 0.15, "moderate": 0.25, "quiet_bg": 0.60},
}

# Raw aggregate inputs of the network-side view, in input order (Table S1, 21 columns).
_MODE_A_FEATURES = (
    "n_connected", "n_new_connections", "n_release", "n_release_request",
    "n_paging", "n_initial_ue_msg", "n_ul_nas", "n_dl_nas", "n_bearer_activated",
    "n_rrc_request", "n_rrc_setup", "n_rrc_setup_complete", "n_rrc_reconfig",
    "n_meas_report", "n_rach_trigger", "n_rach_success",
    "n_attach_request", "n_detach_request", "n_service_request",
    "n_paging_response", "n_rar",
)
# Raw aggregate inputs of the over-the-air view, in input order (Table S1, 8 columns).
# "n_connected" is filled from n_connected_b, the count after C-DRX misses.
_MODE_B_FEATURES = (
    "n_connected", "n_rrc_request", "n_rrc_setup", "n_rrc_setup_complete",
    "n_paging", "n_rach_trigger", "n_rach_success", "n_release_inferred",
)


def build_config() -> ExperimentConfig:
    # ---------------- condition selected through the environment ----------------
    scale_profile = os.environ.get("LTE_SCALE_PROFILE", "large")
    if scale_profile not in SCALE_PROFILES:
        raise ValueError(f"Unknown scale profile: {scale_profile!r}")
    sp = SCALE_PROFILES[scale_profile]

    arrival_profile = os.environ.get("LTE_ARRIVAL_PROFILE", "comprehensive")
    site_comp = os.environ.get("LTE_SITE_COMPOSITION", "0") == "1"
    site = arrival_profile if site_comp else "comprehensive"

    days = int(os.environ.get("LTE_TOTAL_DAYS", 5))
    warmup_days = int(os.environ.get("LTE_WARMUP_DAYS", 1))
    total_slots = int(os.environ.get("LTE_TOTAL_TIME", days * DAY))
    warmup_slots = int(os.environ.get("LTE_WARMUP_SLOTS", warmup_days * DAY))

    mix_name = os.environ.get("LTE_SERVICE_MIX", _SITE_SERVICE_MIX[site] if site_comp else "balanced")
    emp_file = str(_PKG_ROOT / "empirical_idle_gap.json")

    drx = float(os.environ.get("LTE_DRX_MISS", 0.05))
    rel_fn = float(os.environ.get("LTE_RELEASE_FN", 0.05))
    rel_fp = float(os.environ.get("LTE_RELEASE_FP", 0.02))
    rel_delay = float(os.environ.get("LTE_RELEASE_DELAY", 1.5))
    dwell_scale = float(os.environ.get("LTE_DWELL_SCALE", 1.0))
    bg_mix = os.environ.get("LTE_BG_MIX", "balanced")
    if bg_mix not in _BG_MIXES:
        raise ValueError(f"Unknown bg mix: {bg_mix!r}")

    # an empty string counts as not set
    dwell_mix_env = os.environ.get("LTE_DWELL_MIX", "")     # "transient,regular,stationary"
    usage_mix_env = os.environ.get("LTE_USAGE_MIX", "")     # "low,medium,high"

    # ---------------- compositions ----------------
    dwell_w = dict(_SITE_DWELL_MIX[site])
    if dwell_mix_env:
        t, r, s = (float(x) for x in dwell_mix_env.split(","))
        dwell_w = {"transient": t, "regular": r, "stationary": s}
    usage_w = dict(_SITE_USAGE_MIX[site])
    if usage_mix_env:
        lo, me, hi = (float(x) for x in usage_mix_env.split(","))
        usage_w = {"low": lo, "medium": me, "high": hi}

    # Base arrival rate: lambda_0 = (N_target - N_resident) / sum_j pi_j mu_j.
    e_dwell = sum(dwell_w[k] * _DWELL_MEANS[k] * dwell_scale for k in dwell_w)
    n_res = int(os.environ.get("LTE_N_RESIDENTS", sp["n_res"]))
    arrival_base = float(max(1e-6, (sp["n_target"] - n_res) / e_dwell))
    # Initial non-resident count: the rounded product of lambda_0 and sum_j pi_j mu_j.
    n_init = int(round(arrival_base * e_dwell))

    # Per-slot access probability of usage class k before h(t) and g(t) are applied:
    # q_k / sum_u h(u).
    usage_intensity = {
        cls: {"weight": usage_w[cls],
              "access_prob": _SESSIONS_PER_DAY[cls] / _ACTIVE_SECONDS,
              "sessions_per_day_target": _SESSIONS_PER_DAY[cls]}
        for cls in ("low", "medium", "high")
    }

    _bgw = _BG_MIXES[bg_mix]

    sim = SimConfig(
        time=TimeCfg(
            slot_duration_s=1.0, total_slots=total_slots,
            rolling_windows=(3, 5, 10, 60, 300),
            warmup_slots=warmup_slots,
        ),
        topology=TopologyCfg(initial_nonresident_ues=n_init, resident_ues=n_res),
        arrival=ArrivalCfg(
            base_rate=arrival_base,
            diurnal_period_slots=DAY,
            day_scale_range=(0.85, 1.15),
            day_scale_buffer_days=2,
            global_event_prob=2e-5,
            global_event_access_boost=2.2,
            profile=arrival_profile,
            bursts_per_day=1,
            burst_amp_rel=1.4, burst_duration_s=(90.0, 20.0),
        ),
        mobility=MobilityCfg(
            dwell_classes={k: {"weight": dwell_w[k],
                               "mean_dwell": int(round(_DWELL_MEANS[k] * dwell_scale))}
                           for k in ("transient", "regular", "stationary")},
            min_dwell_slots=_MIN_DWELL, resident_exit_pad_slots=9_999,
        ),
        traffic=TrafficCfg(
            usage_intensity=usage_intensity,
            service_types=_service_types(mix_name),
            service_mix_name=mix_name,
            min_service_duration_slots=3,
            activity_factor=_ACTIVITY_FACTOR,
        ),
        rrc=RRCCfg(
            inactivity_timer_s=10,
            detach_on_exit_prob=0.025,
            meas_report_prob_per_slot=0.195,
            nas_ul_on_attach=5, nas_dl_on_attach=6,
        ),
        paging=PagingCfg(
            f_mt_base=0.05,                    # times eta_k: 0.03 / 0.05 / 0.075
            p_engage=0.25,
            mt_voice_per_day=3.0,              # times eta_k: 1.8 / 3.0 / 4.5 calls per day
            response_prob=0.90, page_retry_max=3,
            intensity_factor={"low": 0.6, "medium": 1.0, "high": 1.5},
        ),
        background=BackgroundCfg(
            empirical_idle_gap_file=emp_file,
            # background activity duration N(10, 4^2) s in all three classes
            device_bg_class={
                "chatty":   {"weight": _bgw["chatty"], "bg_burst_mean": 10, "bg_burst_std": 4},
                "moderate": {"weight": _bgw["moderate"], "bg_burst_mean": 10, "bg_burst_std": 4},
                "quiet_bg": {"weight": _bgw["quiet_bg"], "bg_burst_mean": 10, "bg_burst_std": 4},
            },
        ),
        rach=RACHCfg(n_preambles=54, raos_per_slot=200, preamble_trans_max=10),
    )

    observation = ObservationCfg(
        mode_a_features=_MODE_A_FEATURES,
        mode_b_features=_MODE_B_FEATURES,
        drx_miss_prob=drx,
        release_inference=ReleaseInferenceCfg(
            mean_delay_s=rel_delay, delay_std_s=0.5,
            false_negative_prob=rel_fn, false_positive_rate=rel_fp),
    )

    model = ModelCfg(per_ue=PerUeCfg(prune_elapsed=3_600, subsample=60))

    features = FeatureCfg(
        ewma_alphas=(0.1, 0.3), lag_offsets=(1, 2, 3),
        surge_window=600, surge_percentile=97.5, release_spike_percentile=97.5,
        turnover_windows=(60, 300), flow_cumulative_window=600,
        paging_windows=(60, 300),
    )

    return ExperimentConfig(
        name=f"{arrival_profile}{'_site' if site_comp else ''}_{scale_profile}",
        seeds=(101,), modes=("A", "B"),
        scale_profile=scale_profile,
        simulation=sim, observation=observation, features=features, model=model,
    )
