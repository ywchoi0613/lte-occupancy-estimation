"""
simulation/arrival.py: time-varying arrival intensity.

    lambda(t) = lambda_0 * s_d(t) * rho_l(tau(t)) + b(t)
    A(t) ~ Poisson(lambda(t))

lambda_0 is the base arrival rate, s_d the scale factor of the day that contains slot t,
sampled once per day from a uniform distribution, rho_l the mean-normalized daily arrival
profile (arrival_profiles.build_shape) and b(t) a temporary increase in the arrival
intensity. One arrival burst occurs per recorded day: its start time is uniform over the
day, its duration is normal with a minimum of 10 s and its amplitude is a multiple of
lambda_0. No burst is scheduled during the warm-up.

The engine passes the absolute slot u in [0, warm-up + recorded slots). The warm-up is a
whole number of days, so slot 0 and the first recorded slot are both midnight.
"""
from __future__ import annotations

import numpy as np

from ..config.schema import ArrivalCfg
from .arrival_profiles import build_shape

DAY_SLOTS = 86_400


class ArrivalModel:
    def __init__(self, cfg: ArrivalCfg, total_slots_abs: int, warmup_slots: int,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.base = float(cfg.base_rate)
        n_days = total_slots_abs // DAY_SLOTS + cfg.day_scale_buffer_days + 1
        lo, hi = cfg.day_scale_range
        self._day_scale = rng.uniform(lo, hi, size=n_days)

        self._shape = build_shape(cfg.profile)           # one value per minute of the day
        self._mpd = len(self._shape)                     # minutes per day (1440)

        # one arrival burst (start, duration, amplitude) per recorded day
        self._bursts: list[tuple[int, int, float]] = []
        first_rec_day = warmup_slots // DAY_SLOTS
        last_day = total_slots_abs // DAY_SLOTS
        amp = cfg.burst_amp_rel * self.base
        dmean, dstd = cfg.burst_duration_s
        for d in range(first_rec_day, last_day):
            for _ in range(cfg.bursts_per_day):
                start = d * DAY_SLOTS + int(rng.integers(0, DAY_SLOTS))
                dur = max(10, int(rng.normal(dmean, dstd)))
                self._bursts.append((start, dur, amp))

    def shape_at(self, u: int) -> float:
        """rho_l at slot u; all slots of one minute share a value."""
        minute = (u % DAY_SLOTS) * self._mpd // DAY_SLOTS
        return float(self._shape[minute])

    def intensity(self, u: int) -> float:
        day = (u // DAY_SLOTS) % len(self._day_scale)
        m = self.base * self._day_scale[day] * self.shape_at(u)
        burst = sum(a for s, d, a in self._bursts if s <= u < s + d)
        return float(max(0.0, m + burst))
