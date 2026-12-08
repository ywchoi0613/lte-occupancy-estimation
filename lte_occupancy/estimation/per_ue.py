"""
estimation/per_ue.py: PerUE-XGB, the XGB version of the per-UE branch.

A track holds the observed setups and releases of one UE. At a sampling slot t the track
is eligible if the UE is observed as connected or its latest setup or release lies within
the observation timeout. An XGBoost classifier estimates the presence probability of every
eligible track from its feature vector (Table S2), and the raw per-UE occupancy estimate is
the sum of these probabilities:

    N_PerUE,raw(t) = sum_{i in I_t} p_{i,t}

The estimate is updated every `subsample` slots (60) and held in between. UEs without an
observed connection have no track and do not contribute. The isotonic calibration of the
raw estimate is in estimation/fusion.py.
"""
from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from xgboost import XGBClassifier

from ..features.per_ue import per_ue_features_extended
from ..features.cell import observable_surge
from ..event_order import event_key_with_pid


@dataclass
class UETrack:
    """Connection history of one observed UE identity."""
    pid: int
    first_seen: int = 0             # slot of the first observed setup
    last_seen: int = 0              # slot of the latest observed setup or release
    is_connected: bool = False      # between an observed setup and its release
    n_connections: int = 0          # observed connections
    total_active_time: int = 0      # sum of completed connection durations
    _connect_start: int = -1        # setup slot of the ongoing connection
    session_lengths: list = field(default_factory=list)   # completed connection durations
    # bookkeeping of the eligible set in compute_per_ue; not model inputs
    _idx: int = -1                  # creation order of the track
    _live: bool = False             # currently in the eligible set
    _exp_at: int = -1               # slot of the pending timeout check


def _apply_event(tr: UETrack, ev_t: int, et: str) -> None:
    """Update a track with one observed setup or release. At a release, the duration of
    the completed connection is added to the duration statistics."""
    if et == "connect":
        if not tr.is_connected:
            tr.n_connections += 1; tr._connect_start = ev_t
        tr.is_connected = True; tr.last_seen = ev_t
    elif et == "disconnect":
        if tr.is_connected and tr._connect_start >= 0:
            tr.total_active_time += ev_t - tr._connect_start
            tr.session_lengths.append(ev_t - tr._connect_start)
        tr.is_connected = False; tr.last_seen = ev_t; tr._connect_start = -1


def build_perue_xgb(ue_events: dict, ue_meta: dict, train_end: int, seed: int,
                    xgb_clf_params: dict, subsample: int, prune_elapsed: int,
                    cell_context_fn: Callable[[int], dict]):
    """Fit the PerUE-XGB presence classifier on the slots before train_end.

    One training sample is taken per eligible track per sampling slot. Its label is one
    if the UE is physically present at that slot (arrival <= t < departure) and zero
    otherwise. Positive labels are weighted by (1 - p+) / max(p+, 0.01), where p+ is the
    fraction of positive labels. Returns None when there is no training sample.
    """
    # Only setups and releases enter the tracks. Events at or after train_end are not read.
    all_events = [(t, pid, et) for pid, evs in ue_events.items()
                  for t, et in evs if t < train_end and et in ("connect", "disconnect")]
    all_events.sort(key=event_key_with_pid)       # a release before a setup in the same slot
    sample_times = list(range(0, int(train_end), subsample))
    tracks: dict[int, UETrack] = {}
    features, labels = [], []
    ev_idx = 0
    for t in sample_times:
        while ev_idx < len(all_events) and all_events[ev_idx][0] <= t:
            ev_t, pid, et = all_events[ev_idx]
            if pid not in tracks:
                tracks[pid] = UETrack(pid=pid, first_seen=ev_t)
            _apply_event(tracks[pid], ev_t, et)
            ev_idx += 1
        ctx = cell_context_fn(t)
        for pid, tr in tracks.items():
            elapsed = t - tr.last_seen
            if elapsed > prune_elapsed and not tr.is_connected:
                continue                           # past the observation timeout
            meta = ue_meta[pid]
            label = 1 if meta["enter_time"] <= t < meta["exit_time"] else 0
            features.append(per_ue_features_extended(tr, t, ctx))
            labels.append(label)
    if len(features) == 0:
        return None
    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    pos_ratio = y.mean() if len(y) > 0 else 0.5
    spw = (1 - pos_ratio) / max(pos_ratio, 0.01)
    clf = XGBClassifier(**xgb_clf_params, scale_pos_weight=spw, random_state=seed)
    clf.fit(X, y)
    return clf


def compute_per_ue(ue_events, xgb_model, total_time, subsample: int, prune_elapsed: int,
                   cell_context_fn: Callable[[int], dict]):
    """Raw per-UE occupancy estimate for every slot in [0, total_time).

    The eligible set is kept as a list of track indices in creation order. A disconnected
    track leaves it at last_seen + prune_elapsed + 1, the first slot at which its latest
    observation is older than the observation timeout, and returns at its next observed
    event. The probabilities are therefore summed over the eligible tracks in creation
    order at every sampling slot.
    """
    all_events = [(t, pid, et) for pid, evs in ue_events.items()
                  for t, et in evs if et in ("connect", "disconnect")]
    all_events.sort(key=event_key_with_pid)       # a release before a setup in the same slot

    tracks: dict[int, UETrack] = {}     # pid -> track; a returning UE keeps its history
    by_idx: list[UETrack] = []          # creation order -> track
    live: list[int] = []                # indices of the eligible tracks, ascending
    expiry: dict[int, list[int]] = {}   # slot -> indices whose timeout is checked then
    ev_idx = 0
    xgb_est = np.zeros(total_time)
    last_xgb_val = 0.0

    def _schedule(tr: UETrack, now: int) -> None:
        """Register the timeout check of a disconnected track. An older entry of the same
        track is recognized by its _exp_at stamp and skipped when its slot comes."""
        e = tr.last_seen + prune_elapsed + 1
        if e < now:
            e = now
        if tr._exp_at != e:
            expiry.setdefault(e, []).append(tr._idx)
            tr._exp_at = e

    for t in range(total_time):
        while ev_idx < len(all_events) and all_events[ev_idx][0] <= t:
            ev_t, pid, et = all_events[ev_idx]
            tr = tracks.get(pid)
            if tr is None:
                tr = UETrack(pid=pid, first_seen=ev_t)
                tr._idx = len(by_idx)
                by_idx.append(tr)
                tracks[pid] = tr
                live.append(tr._idx)               # the newest index is the largest
                tr._live = True
            _apply_event(tr, ev_t, et)
            if not tr._live:                       # the UE is observed again
                insort(live, tr._idx); tr._live = True
            if not tr.is_connected:                # a connected track has no timeout
                _schedule(tr, t)
            ev_idx += 1

        for idx in expiry.pop(t, ()):
            tr = by_idx[idx]
            if tr._exp_at != t or tr.is_connected:
                continue
            if t - tr.last_seen > prune_elapsed:
                pos = bisect_left(live, idx)
                if pos < len(live) and live[pos] == idx:
                    del live[pos]
                tr._live = False
            else:
                _schedule(tr, t)

        if xgb_model is not None and t % subsample == 0:
            ctx = cell_context_fn(t)
            feat_batch = [per_ue_features_extended(by_idx[i], t, ctx) for i in live]
            if feat_batch:
                probs = xgb_model.predict_proba(np.array(feat_batch, dtype=np.float32))[:, 1]
                last_xgb_val = float(probs.sum())
            else:
                last_xgb_val = 0.0
        xgb_est[t] = last_xgb_val
    return xgb_est


def make_cell_context_fn(df, mode: str, train_end: int, wave_period: int, feat):
    """Cell context of the per-UE input (entries 10 to 13 of Table S2) as a function of
    the slot: the observed connected-UE count of the view, the surge indicator with its
    threshold fitted on the slots before train_end, and the 24-h sine and cosine terms."""
    nc = df["n_connected_b"].values if mode == "B" else df["n_connected"].values
    t_arr = df["t"].values
    _, surge_flag = observable_surge(df, mode, train_end, feat.surge_window,
                                     feat.surge_percentile)

    def ctx(t):
        return {
            "n_connected_t": float(nc[t]) if t < len(nc) else 0.0,
            "surge_flag": float(surge_flag[t]) if t < len(surge_flag) else 0.0,
            "t_sin": float(np.sin(2 * np.pi * t_arr[t] / wave_period)) if t < len(t_arr) else 0.0,
            "t_cos": float(np.cos(2 * np.pi * t_arr[t] / wave_period)) if t < len(t_arr) else 0.0,
        }
    return ctx
