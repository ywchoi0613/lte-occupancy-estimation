"""
config/schema.py: typed configuration (frozen dataclasses).

config/defaults.py builds one ExperimentConfig from these classes. The simulator, the two
observation views and the estimators take their parameters from that object, and
config/registry.py writes the same values to parameter_registry.csv.

Field names carry the unit: *_s is seconds, *_slots is one-second slots, *_prob is a
probability.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


# ----------------------------------------------------------------------
# Time and population
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class TimeCfg:
    slot_duration_s: float            # s, duration of one slot (1 s)
    total_slots: int                  # slots recorded after the warm-up (five days)
    rolling_windows: Tuple[int, ...]  # slots, trailing-statistics windows of Cell-XGB
    warmup_slots: int = 0             # slots simulated before recording starts (one day)

    def seconds_to_slots(self, seconds: float) -> int:
        """Seconds to slots for the RRC inactivity timer, at least one slot."""
        return max(1, round(seconds / self.slot_duration_s))


@dataclass(frozen=True)
class TopologyCfg:
    initial_nonresident_ues: int      # non-resident UEs at initialization
    resident_ues: int                 # N_resident, UEs that stay for the whole simulation


@dataclass(frozen=True)
class ArrivalCfg:
    base_rate: float                  # lambda_0, UE/s
    diurnal_period_slots: int         # T_day = 86,400 slots
    day_scale_range: Tuple[float, float]  # s_d ~ U(low, high), one value per day
    day_scale_buffer_days: int        # extra daily scale factors drawn beyond the simulated days
    global_event_prob: float          # per-slot probability of a temporary service-demand event
    global_event_access_boost: float  # g(t) during that event
    profile: str = "comprehensive"    # arrival profile: resident | office | transport | comprehensive
    bursts_per_day: int = 1           # additive arrival bursts b(t) per recorded day
    burst_amp_rel: float = 1.4        # burst amplitude as a multiple of lambda_0
    burst_duration_s: Tuple[float, float] = (90.0, 20.0)  # N(mean, std) in seconds


@dataclass(frozen=True)
class MobilityCfg:
    # dwell class -> {"weight": pi_j, "mean_dwell": mu_j in slots}
    dwell_classes: Dict[str, Dict[str, float]]
    min_dwell_slots: int              # minimum dwell time
    resident_exit_pad_slots: int      # residents get a departure slot this far past the end


# ----------------------------------------------------------------------
# Traffic, RRC, random access and paging
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class TrafficCfg:
    # usage class -> {"weight", "access_prob", "sessions_per_day_target" (q_k)}
    usage_intensity: Dict[str, Dict[str, float]]
    # service type -> {"weight", "duration_mean", "duration_std", "multi_rrc", ...}
    service_types: Dict[str, dict]
    service_mix_name: str
    min_service_duration_slots: int   # minimum active-traffic duration of a service
    activity_factor: Tuple[float, ...] = ()   # h(t), one value per hour of the day


@dataclass(frozen=True)
class RRCCfg:
    inactivity_timer_s: float         # s, RRC inactivity timer
    detach_on_exit_prob: float        # probability of a Detach Request at physical departure
    meas_report_prob_per_slot: float  # MeasurementReport probability per connected UE per slot
    nas_ul_on_attach: int             # uplink NAS-transport count per attach
    nas_dl_on_attach: int             # downlink NAS-transport count per attach


@dataclass(frozen=True)
class RACHCfg:
    """Random-access model based on 3GPP TS 36.321 and TR 37.868."""
    n_preambles: int                  # contention preambles per access opportunity (54)
    raos_per_slot: int                # access opportunities per slot (200)
    preamble_trans_max: int           # attempts per slot (10)


@dataclass(frozen=True)
class PagingCfg:
    f_mt_base: float                  # base probability that a background reconnection is paged
    p_engage: float                   # probability of a non-voice service after an answered page
    mt_voice_per_day: float           # nominal incoming voice calls per day
    response_prob: float              # response probability per paging transmission
    page_retry_max: int               # paging transmissions per trigger
    intensity_factor: Dict[str, float]  # eta_k by usage class


@dataclass(frozen=True)
class BackgroundCfg:
    empirical_idle_gap_file: str      # empirical idle-gap pools, one per background-reconnection class
    # background-reconnection class -> {"weight", "bg_burst_mean", "bg_burst_std"} (slots)
    device_bg_class: Dict[str, Dict[str, float]]


# ----------------------------------------------------------------------
# Observation views
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ReleaseInferenceCfg:
    mean_delay_s: float               # s, mean release-detection delay
    delay_std_s: float                # s, standard deviation of that delay
    false_negative_prob: float        # probability that an aggregate release is missed
    false_positive_rate: float        # coefficient of N_connected(t) in the Poisson mean of FPs


@dataclass(frozen=True)
class ObservationCfg:
    mode_a_features: Tuple[str, ...]  # network-side raw aggregate inputs (Table S1)
    mode_b_features: Tuple[str, ...]  # over-the-air raw aggregate inputs (Table S1)
    drx_miss_prob: float              # C-DRX miss probability per connected UE per slot
    release_inference: ReleaseInferenceCfg


# ----------------------------------------------------------------------
# Estimator settings that do not come from the hyperparameter search
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PerUeCfg:
    prune_elapsed: int                # slots, observation timeout for disconnected tracks
    subsample: int                    # slots, per-UE sampling interval


@dataclass(frozen=True)
class ModelCfg:
    per_ue: PerUeCfg


@dataclass(frozen=True)
class FeatureCfg:
    """Construction parameters of the Cell-XGB temporal features (Table S3)."""
    ewma_alphas: Tuple[float, ...]
    lag_offsets: Tuple[int, ...]
    surge_window: int                 # slots, history window of the surge indicator
    surge_percentile: float           # percentile of training z-scores that defines a surge
    release_spike_percentile: float   # percentile of training release counts for a release spike
    turnover_windows: Tuple[int, ...]
    flow_cumulative_window: int
    paging_windows: Tuple[int, ...]


# ----------------------------------------------------------------------
# Top level
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class SimConfig:
    """Everything the simulator needs. Observation impairments are not part of it."""
    time: TimeCfg
    topology: TopologyCfg
    arrival: ArrivalCfg
    mobility: MobilityCfg
    traffic: TrafficCfg
    rrc: RRCCfg
    paging: PagingCfg
    background: BackgroundCfg
    rach: RACHCfg
    gc_interval_slots: int = 500      # slots between clean-ups of departed UEs in the UE list


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seeds: Tuple[int, ...]
    modes: Tuple[str, ...]            # "A" = network-side view, "B" = over-the-air view
    scale_profile: str
    simulation: SimConfig
    observation: ObservationCfg
    features: FeatureCfg
    model: ModelCfg
