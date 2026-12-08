"""
observation/mode_b.py: over-the-air view (code mode "B").

The over-the-air view represents a passive LTE monitor inside the cell coverage that has no
access to the logs of the serving network. It is built from the same simulated events as
the network-side view, with three observation impairments (Over-the-air impairment
generation section of the Supplemental Information):

  C-DRX misses
      M_t ~ Binomial(N_connected(t), p_miss) and c_t = N_connected(t) - M_t.
      The result is the column n_connected_b.
  Aggregate release count
      Each actual release is omitted with probability p_FN. A retained release is recorded
      D = max(0, round(X)) slots later, X ~ N(mu_D, sigma_D^2), if that slot lies inside
      the observation interval. F_t ~ Poisson(kappa_FP * N_connected(t)) additional
      releases are added to every slot. The result is the column n_release_inferred.
  Per-UE release times
      Every release in a per-UE connection history gets an independent delay sample from
      the same distribution. A later setup of the same UE closes the preceding observed
      connection if its release has not been detected by then. Release FNs and FPs act on
      the aggregate count only; the individual histories use the release-delay model.

Every RRC connection setup is observed without omission or delay, and a UE keeps its
S-TMSI while it stays in the cell, so one track holds all connections of one UE.

Each of the three impairments has its own random generator, seeded from the run seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config.schema import ObservationCfg, ReleaseInferenceCfg
from ..event_order import event_key


def _release_inference(release_actual, n_connected, cfg: ReleaseInferenceCfg,
                       total_time: int, seed: int = 0):
    """Aggregate release count of the over-the-air view: release FNs, release-detection
    delays and release FPs applied to the actual release counts."""
    rng = np.random.default_rng(seed)
    inferred = np.zeros(total_time, dtype=np.int32)
    for t in range(total_time):
        for _ in range(int(release_actual[t])):
            if rng.random() < cfg.false_negative_prob:
                continue
            # a release cannot be detected before it happens: negative samples become zero
            delay = max(0.0, rng.normal(cfg.mean_delay_s, cfg.delay_std_s))
            new_t = t + int(round(delay))
            if new_t < total_time:
                inferred[new_t] += 1
    for t in range(total_time):
        n_fp = rng.poisson(cfg.false_positive_rate * max(0, int(n_connected[t])))
        inferred[t] += n_fp
    return inferred


def _drx_degraded_connected(n_connected_truth, drx_miss_prob: float, seed: int = 0):
    """Connected-UE count after C-DRX misses."""
    rng = np.random.default_rng(seed + 9999)
    n = np.array(n_connected_truth, dtype=np.int32)
    miss = rng.binomial(np.maximum(n, 0), drx_miss_prob)
    return n - miss


class ModeBObserver:
    mode = "B"

    def __init__(self, cfg: ObservationCfg, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.feature_columns = list(cfg.mode_b_features)

    def annotate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add n_release_inferred and n_connected_b to the simulated DataFrame in place
        and return it."""
        df["n_release_inferred"] = _release_inference(
            df["n_release"].values, df["n_connected"].values,
            self.cfg.release_inference, total_time=len(df), seed=self.seed)
        df["n_connected_b"] = _drx_degraded_connected(
            df["n_connected"].values, self.cfg.drx_miss_prob, seed=self.seed)
        return df

    def observe_ue_events(self, ue_events: dict, ue_meta: dict, total_time: int):
        """Per-UE connection histories of the over-the-air view.

        The recorded events of a UE are paired into connections (setup, release or None):

          setup     observed at its slot.
          release   observed at release + D, with D sampled as for the aggregate count.
                    The observed release is moved forward to the next setup of the same
                    UE when it would fall after it. A release whose observed slot lies at
                    or after total_time is not in the history, and the track stays
                    connected.
          a connection without a recorded release has no observed release.
          gt_exit   the departure slot recorded by the simulator is passed through. It is
                    not an observation, and no estimator reads it.

        When a release and the next setup fall in the same slot, the release is processed
        first (event_key). ue_meta is returned as a copy: the presence labels use the
        actual arrival and departure slots.
        """
        ri = self.cfg.release_inference
        rng = np.random.default_rng(self.seed + 4242)
        new_events: dict = {}
        for pid, evs in ue_events.items():
            sev = sorted(evs, key=event_key)
            passthrough = [(t, et) for (t, et) in sev
                           if et not in ("connect", "disconnect")]
            # pair setups and releases into connections: (setup slot, release slot or None)
            episodes: list = []
            open_c = None
            for (t, et) in sev:
                if et == "connect":
                    if open_c is not None:
                        episodes.append((open_c, None))
                    open_c = t
                elif et == "disconnect":
                    if open_c is not None:
                        episodes.append((open_c, t)); open_c = None
            if open_c is not None:
                episodes.append((open_c, None))       # still connected at the end
            # observed setup and release of each connection
            out = list(passthrough)
            for idx, (c_t, d_t) in enumerate(episodes):
                out.append((c_t, "connect"))
                if d_t is None:
                    continue
                delay = max(0, int(round(rng.normal(ri.mean_delay_s, ri.delay_std_s))))
                obs_d = d_t + delay
                if idx + 1 < len(episodes):           # the next setup closes this connection
                    obs_d = min(obs_d, episodes[idx + 1][0])
                if obs_d < total_time:
                    out.append((obs_d, "disconnect"))
            out.sort(key=event_key)
            new_events[pid] = out
        return new_events, dict(ue_meta)
