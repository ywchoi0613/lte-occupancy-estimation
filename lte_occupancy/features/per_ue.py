"""
features/per_ue.py: ordered per-UE numerical input (Table S2).

The same 13 entries are used in both observation views. In the over-the-air view the
track holds release times subject to release-detection delays, and the cell context holds
the connected-UE count after C-DRX misses.
"""
from __future__ import annotations

import numpy as np


def per_ue_features_extended(tr, t: int, cell_context: dict) -> list:
    """Input vector of track tr at slot t.

    tr            a UETrack (estimation/per_ue.py) updated with the observations through t
    cell_context  {"n_connected_t", "surge_flag", "t_sin", "t_cos"} at slot t
    """
    elapsed = t - tr.last_seen              # since the latest observed setup or release
    tk = max(1, t - tr.first_seen)          # track age tau, at least one slot
    return [
        elapsed,                                                    # 1 observation recency
        1.0 if tr.is_connected else 0.0,                            # 2 connected-state indicator
        tr.n_connections,                                           # 3 connection count k
        np.mean(tr.session_lengths) if tr.session_lengths else 0.0, # 4 mean connection duration
        tr.n_connections / tk * 1000,                               # 5 connections per 1,000 slots
        0.0,                                                        # 6 constant entry
        tr.total_active_time / tk,                                  # 7 completed connection-time ratio
        tk,                                                         # 8 track age
        np.std(tr.session_lengths) if len(tr.session_lengths) > 1 else 0.0,  # 9 duration variability
        float(cell_context["n_connected_t"]),                       # 10 observed connected-UE count
        float(cell_context["surge_flag"]),                          # 11 surge indicator
        float(cell_context["t_sin"]),                               # 12 time of day (sine)
        float(cell_context["t_cos"]),                               # 13 time of day (cosine)
    ]
