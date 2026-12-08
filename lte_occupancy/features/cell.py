"""
features/cell.py: cell-level temporal features.

build_cell_features constructs the Cell-XGB input in the calculation order of Table S3,
and build_cell_lstm_features constructs the smaller Cell-LSTM input. Both start from the
raw aggregate inputs of one observation view (Table S1).

The signals of view v used below (Supplemental Information):

    signal                       network-side ("A")      over-the-air ("B")
    c_t  connected-UE count      n_connected             n_connected_b
    a_t  establishment count     n_new_connections       n_rrc_setup_complete
    r_t  release count           n_release               n_release_inferred

Every feature uses observations through the current slot. The surge threshold and the
release-spike threshold are fitted on the slots before train_end and applied to the whole
trace.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..config.schema import FeatureCfg


def _new_and_release_signals(df: pd.DataFrame, mode: str):
    """a_t and r_t of one view."""
    if mode == "A":
        new_s = df["n_new_connections"].astype(float)
        rel_s = df["n_release"].astype(float)
    else:
        new_s = df["n_rrc_setup_complete"].astype(float)
        rel_s = df["n_release_inferred"].astype(float)
    return new_s.reset_index(drop=True), rel_s.reset_index(drop=True)


def observable_surge(df: pd.DataFrame, mode: str, train_end: int,
                     window: int, percentile: float):
    """Surge score q_t and surge indicator u_t.

    q_t = (a_t - m_{t-1}) / (s_{t-1} + 1), where m and s are the mean and the sample
    standard deviation of a over the preceding `window` slots (the available preceding
    slots at the start; q_t = 0 while either is undefined). u_t = 1[q_t > theta], and
    theta is the given percentile of q over the slots before train_end.
    Returns (q, u) as float32 arrays of length len(df).
    """
    new_s, _ = _new_and_release_signals(df, mode)
    roll_mean = new_s.rolling(window, min_periods=1).mean().shift(1)
    roll_std = new_s.rolling(window, min_periods=1).std().shift(1)
    surge_z = ((new_s - roll_mean) / (roll_std + 1.0)).fillna(0.0).values.astype(np.float32)
    train_z = surge_z[:train_end]
    thr = float(np.percentile(train_z, percentile)) if train_z.size > 0 else 0.0
    surge_flag = (surge_z > thr).astype(np.float32)
    return surge_z, surge_flag


def _add_ewma(out: pd.DataFrame, cols: list, ewma_alphas) -> pd.DataFrame:
    """Exponential smoothing e_t = alpha b_t + (1 - alpha) e_{t-1}, starting from the
    first value, for every column b of the base-column snapshot."""
    for c in cols:
        s = out[c]
        for alpha in ewma_alphas:
            out[f"{c}_ewma_{alpha:.1f}"] = s.ewm(alpha=alpha, adjust=False).mean()
    return out


def _add_lagged_interactions(out: pd.DataFrame, src: pd.DataFrame, mode: str,
                             lag_offsets) -> pd.DataFrame:
    """Lagged products: a_{t-k} r_{t-j}, a_{t-k} c_t and, in the network-side view,
    n_paging_response at t-k times c_t. Missing lagged values are zero."""
    if mode == "A":
        new_s = src["n_new_connections"].astype(float)
        rel_s = src["n_release"].astype(float)
        nc_s = src["n_connected"].astype(float)
    else:
        new_s = src["n_rrc_setup_complete"].astype(float)
        rel_s = src["n_release_inferred"].astype(float)
        nc_s = src["n_connected_b"].astype(float)
    for k in lag_offsets:
        for j in lag_offsets:
            out[f"lag_new{k}_rel{j}"] = new_s.shift(k).fillna(0) * rel_s.shift(j).fillna(0)
        out[f"lag_new{k}_nc"] = new_s.shift(k).fillna(0) * nc_s
    if mode == "A":
        pr_s = src["n_paging_response"].astype(float)
        for k in lag_offsets:
            out[f"lag_pr{k}_nc"] = pr_s.shift(k).fillna(0) * nc_s
    return out


def _add_delta(out: pd.DataFrame, cols: list) -> pd.DataFrame:
    """One- and two-slot differences of every base column; undefined differences are zero."""
    for c in cols:
        out[f"d_{c}"] = out[c].diff().fillna(0)
        out[f"d2_{c}"] = out[c].diff(2).fillna(0)
    return out


def _slots_since(flag) -> np.ndarray:
    """Slots since the last slot where flag was true; the current slot index before the
    first such slot."""
    n = len(flag)
    out = np.zeros(n, dtype=np.float32)
    last = -1
    for t in range(n):
        if flag[t]:
            last = t
        out[t] = (t - last) if last >= 0 else t
    return out


def _add_time_since(out: pd.DataFrame, src: pd.DataFrame, mode: str,
                    train_end: int, feat: FeatureCfg) -> pd.DataFrame:
    """Surge score, surge indicator and the three recency features."""
    surge_z, surge_flag = observable_surge(src, mode, train_end, feat.surge_window,
                                           feat.surge_percentile)
    out["surge_z"] = surge_z
    out["surge_flag"] = surge_flag
    out["time_since_observed_surge"] = _slots_since(surge_flag > 0)

    if mode == "A":
        out["time_since_paging_resp"] = _slots_since(src["n_paging_response"].values > 0)

    # release spike: r_t above the percentile of the release counts before train_end
    rel = src["n_release"].values if mode == "A" else src["n_release_inferred"].values
    train_rel = rel[:train_end]
    thresh = np.percentile(train_rel, feat.release_spike_percentile) if train_rel.size > 0 else 0
    out["time_since_release_spike"] = _slots_since(rel > thresh)
    return out


def build_cell_features(df: pd.DataFrame, mode: str, bs_features: Sequence[str],
                        train_end: int, wave_period: int,
                        rolling_windows: Sequence[int], feat: FeatureCfg) -> pd.DataFrame:
    """Cell-XGB input of one view (Table S3).

    df          simulated DataFrame with the over-the-air columns added
    mode        "A" (network-side) or "B" (over-the-air)
    bs_features raw aggregate input columns of the view, in input order
    train_end   exclusive end of the fitting interval of the two thresholds
    wave_period T_day in slots
    """
    df_view = df.copy()
    if mode == "B":
        df_view["n_connected"] = df["n_connected_b"]       # count after C-DRX misses
    out = df_view[list(bs_features)].copy()

    if mode == "A":
        new_conn_signal = df["n_new_connections"].values.astype(float)
        rel_signal = df["n_release"].values.astype(float)
    else:
        new_conn_signal = df["n_rrc_setup_complete"].values.astype(float)
        rel_signal = df["n_release_inferred"].values.astype(float)
    new_s = pd.Series(new_conn_signal)
    rel_s = pd.Series(rel_signal)

    # net connection flow and its trailing sum
    out["delta_flow"] = new_conn_signal - rel_signal
    out["delta_flow_cum"] = pd.Series(out["delta_flow"]).rolling(
        feat.flow_cumulative_window, min_periods=1).sum().values
    # turnover ratio: releases over establishments plus one
    for w in feat.turnover_windows:
        out[f"turnover_ratio_{w}"] = (
            rel_s.rolling(w, min_periods=1).sum().values /
            (new_s.rolling(w, min_periods=1).sum().values + 1.0)
        )
    # time of day
    t_arr = df["t"].values
    out["t_sin"] = np.sin(2 * np.pi * t_arr / wave_period)
    out["t_cos"] = np.cos(2 * np.pi * t_arr / wave_period)
    if mode == "A":
        # paging-response rate and measurement reports per connected UE
        pg = pd.Series(df["n_paging"].values.astype(float))
        resp = pd.Series(df["n_paging_response"].values.astype(float))
        for w in feat.paging_windows:
            out[f"paging_resp_rate_{w}"] = (
                resp.rolling(w, min_periods=1).sum().values /
                (pg.rolling(w, min_periods=1).sum().values + 1.0)
            )
        out["meas_per_conn"] = (
            df["n_meas_report"].values.astype(float) /
            np.maximum(df["n_connected"].values, 1)
        )
    base_cols = list(out.columns)      # base-column snapshot B

    out = _add_ewma(out, base_cols, feat.ewma_alphas)
    out = _add_lagged_interactions(out, df, mode, feat.lag_offsets)
    out = _add_delta(out, base_cols)
    out = _add_time_since(out, df, mode, train_end=train_end, feat=feat)

    # Trailing expansion: mean and sample standard deviation of every column built so far.
    # Full windows are required, and undefined outputs become zero in the final fillna.
    for c in list(out.columns):
        for w in rolling_windows:
            out[f"{c}_ma_{w}"] = out[c].rolling(w).mean()
            out[f"{c}_std_{w}"] = out[c].rolling(w).std()

    return out.fillna(0)


# Trailing window of the Cell-LSTM input, in slots.
CELL_LSTM_SHORT_WINDOWS = (5,)


def build_cell_lstm_features(df: pd.DataFrame, mode: str, bs_columns: Sequence[str],
                             short_windows: Sequence[int] = CELL_LSTM_SHORT_WINDOWS
                             ) -> pd.DataFrame:
    """Cell-LSTM input of one view.

    Each raw column b contributes four entries, grouped by raw column in the input order
    of the view: b_t, the one-slot difference b_t - b_{t-1}, and the trailing mean and
    sample standard deviation over five slots. The rolling statistics use the available
    prefix at the start of recording, and undefined differences and standard deviations
    are zero. The over-the-air view reads n_connected_b for the connected-UE count. No
    threshold is fitted, so the input does not depend on a training interval.
    """
    df_view = df.copy()
    if mode == "B":
        df_view["n_connected"] = df_view["n_connected_b"]
    cols: dict[str, np.ndarray] = {}
    for c in bs_columns:
        s = df_view[c].astype(float)
        cols[c] = s.values
        cols[f"d_{c}"] = s.diff().fillna(0.0).values
        for w in short_windows:
            cols[f"{c}_ma{w}"] = s.rolling(w, min_periods=1).mean().values
            cols[f"{c}_sd{w}"] = s.rolling(w, min_periods=1).std().fillna(0.0).values
    return pd.DataFrame(cols, index=df.index).astype(np.float32)
