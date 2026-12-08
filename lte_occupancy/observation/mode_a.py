"""
observation/mode_a.py: network-side view (code mode "A").

The network-side view represents an observer with access to the logs of the serving eNB and
MME. It takes the connected-UE count from the RRC contexts of the eNB and the event counts
of every slot as the simulator generated them, so this observer only declares its raw
aggregate input columns (Table S1, 21 columns). Successive RRC connections of a UE are
associated through the persistent UE identity of the serving network, so the per-UE
connection histories are used as recorded.
"""
from __future__ import annotations

from ..config.schema import ObservationCfg


class ModeAObserver:
    mode = "A"

    def __init__(self, cfg: ObservationCfg):
        self.feature_columns = list(cfg.mode_a_features)
