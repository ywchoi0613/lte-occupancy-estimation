"""
simulation/arrival_profiles.py: the four daily arrival profiles rho_l.

Each profile is a sum of Gaussian components on a circular 24-h axis over a positive
baseline, evaluated once per minute and normalized by its daily mean (Diurnal arrival
profiles section of the Supplemental Information).

The peak times, where reported, and the peak-to-valley ratios are based on the weekday
mobile data-traffic patterns of Wang et al. (2015), "Understanding Mobile Traffic Patterns
of Large Scale Cellular Towers in Urban Environment", ACM IMC 2015 (about 9,600 base
stations in Shanghai):

  profile        principal peak(s)   target peak-to-valley ratio
  -----------    -----------------   ---------------------------
  resident       21:30                 8.93
  office         10:30                22.99
  transport      08:00 and 18:00     133.33
  comprehensive  12:00 and 21:30       9.47

The source gives no peak times for the comprehensive pattern, so its two peaks are set for
the simulation. The reported traffic volumes are not UE arrivals: only the temporal shape
is taken from them, and the base arrival rate is determined separately.
"""
from __future__ import annotations

import numpy as np

# Baseline and components (center hour, width in hours, height) of each profile.
_PROFILE_PARAMS: dict[str, dict] = {
    "resident": dict(
        floor=0.140,
        bumps=[(21.5, 2.30, 1.32), (7.5, 1.40, 0.28), (12.5, 2.0, 0.22)],
    ),
    "office": dict(
        floor=0.060,
        bumps=[(10.5, 1.55, 1.30), (15.0, 2.30, 0.70)],
    ),
    "transport": dict(
        floor=0.0118,
        bumps=[(8.0, 1.05, 1.52), (18.0, 1.20, 1.56)],
    ),
    "comprehensive": dict(
        floor=0.125,
        bumps=[(21.5, 2.10, 1.13), (12.0, 2.30, 1.05), (8.0, 1.2, 0.30)],
    ),
}

# Principal peak hours and target peak-to-valley ratios, used by profile_report().
TARGETS: dict[str, dict] = {
    "resident":      dict(peaks_h=(21.5,),      pv=8.93),
    "office":        dict(peaks_h=(10.5,),      pv=22.99),
    "transport":     dict(peaks_h=(8.0, 18.0),  pv=133.33),
    "comprehensive": dict(peaks_h=(12.0, 21.5), pv=9.47),
}


def _wrapped_gauss(h: np.ndarray, center: float, sigma: float) -> np.ndarray:
    """Gaussian component on the 24-h circle (shortest circular distance)."""
    d = np.abs(h - center)
    d = np.minimum(d, 24.0 - d)
    return np.exp(-(d * d) / (2.0 * sigma * sigma))


def build_shape(profile: str, n_minutes: int = 1440) -> np.ndarray:
    """Per-minute profile, evaluated at the middle of each minute, with daily mean 1."""
    if profile not in _PROFILE_PARAMS:
        raise ValueError(f"Unknown arrival profile: {profile!r}. "
                         f"Valid: {sorted(_PROFILE_PARAMS)}")
    prm = _PROFILE_PARAMS[profile]
    h = (np.arange(n_minutes) + 0.5) * (24.0 / n_minutes)
    g = np.full(n_minutes, float(prm["floor"]))
    for c, s, ht in prm["bumps"]:
        g += ht * _wrapped_gauss(h, c, s)
    g /= g.mean()
    return g


def profile_report(profile: str) -> dict:
    """Peak hours and peak-to-valley ratio of a constructed profile next to its targets."""
    g = build_shape(profile)
    h = (np.arange(len(g)) + 0.5) * (24.0 / len(g))
    tgt = TARGETS[profile]
    peaks = []
    for pk in tgt["peaks_h"]:
        # highest point within 3 h of the target peak
        m = (np.abs(np.minimum(np.abs(h - pk), 24 - np.abs(h - pk))) <= 3.0)
        idx = np.argmax(np.where(m, g, -np.inf))
        peaks.append(float(h[idx]))
    return {
        "profile": profile,
        "peaks_h_target": tgt["peaks_h"], "peaks_h_achieved": tuple(peaks),
        "pv_target": tgt["pv"], "pv_achieved": float(g.max() / g.min()),
        "mean": float(g.mean()),
    }


def all_reports() -> list[dict]:
    return [profile_report(p) for p in _PROFILE_PARAMS]


if __name__ == "__main__":
    for r in all_reports():
        print(r)
