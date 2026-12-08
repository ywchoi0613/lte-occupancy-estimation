"""
estimation/fusion.py: isotonic calibration, OOF predictions, fusion vector, learned gate
and the LSTM models.

The hybrid occupancy estimator has a cell-level branch, a per-UE branch and a learned gate:

    Cell-XGB  + PerUE-XGB   -> Hybrid-XGB
    Cell-LSTM + PerUE-LSTM  -> Hybrid-LSTM

    N_Hybrid(t) = w_t * N_cell(t) + (1 - w_t) * N_PerUE(t),   0 <= w_t <= 1

Training order within the training interval [0, train_end):

  1. OOF predictions of both branches with an expanding window over four chronological
     blocks. The first block only trains; for each later block the branch model is fitted
     on all preceding blocks and predicts that block. The fitted thresholds of the features
     (surge, release spike) and the LSTM standardization statistics are computed again for
     every fold from its own training blocks.
  2. The isotonic calibration function g_cal is fitted on the raw OOF per-UE estimates R_t
     and the ground-truth occupancy.
  3. The gate is trained on fusion vectors built from the OOF cell-level estimates C_t, the
     calibrated OOF per-UE estimates P_t = g_cal(R_t) and the aggregate observations.

For evaluation the two branches are fitted on the whole training interval, and g_cal and
the gate are applied to their estimates.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from .per_ue import (UETrack, _apply_event, build_perue_xgb, compute_per_ue,
                     make_cell_context_fn)
from ..features.per_ue import per_ue_features_extended
from ..features.cell import build_cell_features
from ..event_order import event_key_with_pid

try:
    import torch
    import torch.nn as nn
    _TORCH = True
except Exception:                         # the XGB models run without torch
    _TORCH = False


# ======================================================================================
# isotonic calibration of the raw per-UE occupancy estimate
# ======================================================================================
def _apply_finite(fn, v):
    """Apply fn to the finite entries; NaN entries stay NaN."""
    v = np.asarray(v, np.float64)
    out = np.full(v.shape, np.nan)
    m = np.isfinite(v)
    if m.any():
        out[m] = fn(v[m])
    return out


def fit_perue_calibrator(oof_perue, y, lo, hi):
    """Fit g_cal on the slots of [lo, hi) with a valid raw OOF per-UE estimate.

    g_cal is the nondecreasing function that minimizes the squared difference between
    g_cal(R_t) and N_present(t) (scikit-learn IsotonicRegression). A raw estimate outside
    the fitted input range gets the calibrated value at the nearest endpoint of that
    range. Returns a callable. With fewer than ten valid slots, or when the raw estimates
    are constant, the callable returns its input unchanged."""
    x = np.asarray(oof_perue, np.float64)[lo:hi]
    t = np.asarray(y, np.float64)[lo:hi]
    m = np.isfinite(x) & np.isfinite(t)
    if m.sum() < 10 or np.ptp(x[m]) < 1e-9:
        return lambda v: np.asarray(v, np.float64)
    x, t = x[m], t[m]
    iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
    iso.fit(x, t)
    return lambda v: _apply_finite(iso.predict, v)


# ======================================================================================
# expanding-window OOF predictions over the training interval [0, train_end)
# ======================================================================================
def _fold_bounds(train_end: int, n_folds: int):
    """Block boundaries 0 = b_0 < b_1 < ... < b_n = train_end."""
    return [int(round(train_end * i / n_folds)) for i in range(n_folds + 1)]


def oof_cell_xgb(df, mode, dsm, y, train_end, params, seed, n_folds=4):
    """OOF Cell-XGB estimates on [b_1, train_end); NaN on the first block. The features
    are built again for every fold, so the surge and release-spike thresholds use only the
    blocks the fold trains on."""
    b = _fold_bounds(train_end, n_folds)
    oof = np.full(len(y), np.nan, dtype=np.float32)
    for i in range(1, n_folds):
        tr_end, pr_end = b[i], b[i + 1]
        feat = build_cell_features(df, mode, dsm["bs"], train_end=tr_end,
                                   wave_period=dsm["wave_period"],
                                   rolling_windows=dsm["rolling"], feat=dsm["feat"])
        X = feat.values.astype(np.float32)
        m = XGBRegressor(**params, random_state=seed)
        m.fit(X[:tr_end], y[:tr_end])
        oof[tr_end:pr_end] = m.predict(X[tr_end:pr_end])
    return oof


def oof_perue_xgb(df, mode, dsm, y, train_end, clf_params, seed, n_folds=4):
    """Raw OOF PerUE-XGB estimates R_t on [b_1, train_end); NaN on the first block. The
    cell context is built again for every fold with the fold's surge threshold."""
    b = _fold_bounds(train_end, n_folds)
    oof = np.full(len(y), np.nan, dtype=np.float32)
    ev, mt = dsm["events"], dsm["meta"]
    sub, prune = dsm["subsample"], dsm["prune"]
    for i in range(1, n_folds):
        tr_end, pr_end = b[i], b[i + 1]
        fold_ctx = make_cell_context_fn(df, mode=mode, train_end=tr_end,
                                        wave_period=dsm["wave_period"], feat=dsm["feat"])
        clf = build_perue_xgb(ev, mt, tr_end, seed=seed, xgb_clf_params=clf_params,
                              subsample=sub, prune_elapsed=prune, cell_context_fn=fold_ctx)
        xgb_pred = compute_per_ue(ev, clf, len(y), subsample=sub, prune_elapsed=prune,
                                  cell_context_fn=fold_ctx)
        oof[tr_end:pr_end] = xgb_pred[tr_end:pr_end]
    return oof


def oof_cell_lstm(df, mode, dsm, y, train_end, params, seed, device, n_folds=4):
    """OOF Cell-LSTM estimates on [b_1, train_end); NaN on the first block. The Cell-LSTM
    input has no fitted threshold, so only the network and its standardization statistics
    are fitted again for every fold."""
    b = _fold_bounds(train_end, n_folds)
    oof = np.full(len(y), np.nan, dtype=np.float32)
    X = dsm["X_cell_lstm"]
    for i in range(1, n_folds):
        tr_end, pr_end = b[i], b[i + 1]
        full, _ = train_lstm_regressor(
            Z_train=X, y_train=y, train_idx=range(0, tr_end),
            Z_eval=X, y_eval=y, eval_idx=range(tr_end, pr_end),
            device=device, seed=seed, train_forbid_boundaries=(),
            eval_forbid_boundaries=(), **_lstm_reg_kwargs(params))
        oof[tr_end:pr_end] = full[tr_end:pr_end]
    return oof


# ======================================================================================
# fusion vector (Table S4)
# ======================================================================================
def build_fusion_features(cell_pred, perue_pred, df, mode: str, windows=(10, 60)) -> pd.DataFrame:
    """Ordered fusion vector z_t of one view: the two branch estimates, their
    disagreement, the gate context and the moving averages of the two estimates.

    cell_pred and perue_pred are the cell-level estimate and the calibrated per-UE
    estimate (C_t and P_t when the gate is trained). The connected-count standard
    deviations and the paging-response rate need full windows and are zero before that.
    The moving averages use the finite predictions available in the trailing window."""
    cp = np.asarray(cell_pred, dtype=np.float64)
    pp = np.asarray(perue_pred, dtype=np.float64)
    f = pd.DataFrame(index=np.arange(len(cp)))
    f["cell_pred"] = cp                              # 1 cell-level estimate
    f["perue_pred"] = pp                             # 2 calibrated per-UE estimate
    f["pred_diff"] = pp - cp                         # 3 estimate difference
    f["pred_absdiff"] = np.abs(pp - cp)              # 4 absolute difference
    f["pred_ratio"] = pp / (cp + 1.0)                # 5 estimate ratio
    w0, w1 = windows

    def col(name):
        return df[name].astype(float)

    conn = col("n_connected_b") if mode == "B" else col("n_connected")
    f["conn_obs"] = conn.values                                   # 6 connected-UE count c_t
    f["conn_delta"] = conn.diff().fillna(0).values                # 7 connected-count change
    f["conn_std_w0"] = conn.rolling(w0).std().fillna(0).values    # 8 variability, 10 slots
    f["conn_std_w1"] = conn.rolling(w1).std().fillna(0).values    # 9 variability, 60 slots
    rel = col("n_release_inferred") if mode == "B" else col("n_release")
    f["release_obs"] = rel.values                                 # 10 release count r_t
    if mode == "A":
        f["new_conn"] = col("n_new_connections").values           # 11 establishment count a_t
        f["paging_resp_rate"] = (col("n_paging_response").rolling(w1).sum()
                                 / (col("n_paging").rolling(w1).sum() + 1)).fillna(0).values  # 12
    else:
        f["new_conn"] = col("n_rrc_setup_complete").values        # 11 establishment count a_t
        f["paging_resp_rate"] = np.zeros(len(cp), dtype=np.float64)   # 12 zero over the air
    f["cell_pred_ma"] = pd.Series(cp).rolling(w0, min_periods=1).mean().values    # 13
    f["perue_pred_ma"] = pd.Series(pp).rolling(w0, min_periods=1).mean().values   # 14
    return f.astype(np.float32)


# ======================================================================================
# fusion methods
# ======================================================================================
# The hyperparameter search considers three fusion methods (Table S5):
#   direct    the model predicts the occupancy from the fusion vector
#   residual  the model predicts a correction that is added to the cell-level estimate
#   gated     the model predicts the weight w_t of the cell-level estimate
# Gated fusion was selected for Hybrid-XGB and Hybrid-LSTM (Table S6).
FUSION_MODES = ("direct", "residual", "gated")


def gate_target(y, cell, perue, eps=1e-3):
    """Target weight w*_t of the Hybrid-XGB gate: (N_present - P_t) / (C_t - P_t) clipped
    to [0, 1] where |C_t - P_t| > eps, and 0.5 elsewhere."""
    y = np.asarray(y, np.float64); cell = np.asarray(cell, np.float64)
    perue = np.asarray(perue, np.float64)
    denom = cell - perue
    safe = np.abs(denom) > eps
    w = np.where(safe, (y - perue) / np.where(safe, denom, 1.0), 0.5)
    return np.clip(w, 0.0, 1.0)


def blend(cell, perue, w):
    """w * cell + (1 - w) * perue with w clipped to [0, 1]."""
    w = np.clip(np.asarray(w, np.float64), 0.0, 1.0)
    return w * np.asarray(cell, np.float64) + (1.0 - w) * np.asarray(perue, np.float64)


def fit_hybrid_xgb(Z_tr, y_tr, cell_tr, perue_tr, params, seed, fusion_mode: str):
    """Fit the XGBoost regressor of Hybrid-XGB on fusion vectors. Its target is the
    occupancy (direct), the occupancy minus the cell-level estimate (residual) or the
    target weight w*_t (gated). Returns {"model", "fusion_mode"}."""
    if fusion_mode == "residual":
        target = y_tr - cell_tr
    elif fusion_mode == "gated":
        target = gate_target(y_tr, cell_tr, perue_tr)
    else:
        target = y_tr
    m = XGBRegressor(**params, random_state=seed)
    m.fit(Z_tr, target)
    return {"model": m, "fusion_mode": fusion_mode}


def predict_hybrid_xgb(fitted, Z, cell_pred, perue_pred):
    """Hybrid-XGB occupancy estimate from the dict returned by fit_hybrid_xgb. For gated
    fusion the predicted weight is clipped to [0, 1] before the two estimates are combined."""
    fusion_mode = fitted["fusion_mode"]
    out = fitted["model"].predict(Z)
    if fusion_mode == "residual":
        return cell_pred + out
    if fusion_mode == "gated":
        return blend(cell_pred, perue_pred, out)
    return out


# ======================================================================================
# LSTM regressor used by Cell-LSTM and Hybrid-LSTM
# ======================================================================================
if _TORCH:
    class SeqLSTMRegressor(nn.Module):
        """LSTM over an input sequence. The recurrent output at the last step passes
        through a fully connected layer with 32 units, a ReLU, dropout and a final fully
        connected layer with one output. Recurrent-layer dropout is applied between LSTM
        layers when there is more than one."""
        def __init__(self, input_size, hidden_size=64, num_layers=1, dropout=0.0):
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                                num_layers=num_layers,
                                dropout=dropout if num_layers > 1 else 0.0,
                                batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(32, 1))

        def forward(self, x):
            seq, _ = self.lstm(x)
            return self.head(seq[:, -1, :]).squeeze(-1)


def _lstm_reg_kwargs(params: dict) -> dict:
    """The six LSTM hyperparameters of a parameter dict; other keys are ignored."""
    return dict(seq_len=int(params["seq_len"]), hidden_size=int(params["hidden_size"]),
                num_layers=int(params["num_layers"]), dropout=float(params["dropout"]),
                lr=float(params["lr"]), epochs=int(params["epochs"]))


def make_windows(Z: np.ndarray, y: np.ndarray, idx_range, seq_len: int,
                 forbid_boundaries=()):
    """Input sequences of seq_len consecutive one-second vectors ending at each t of
    idx_range, with the target y[t]. A sequence is skipped when it would start before
    slot 0, cross one of forbid_boundaries (the OOF fold boundaries, so that no training
    sequence mixes two folds) or contain a non-finite vector or target."""
    fb = sorted(set(forbid_boundaries))
    Xs, ys, ts = [], [], []
    for t in idx_range:
        lo = t - seq_len + 1
        if lo < 0:
            continue
        if any(lo < bnd <= t for bnd in fb):
            continue
        win = Z[lo:t + 1]
        if not np.isfinite(win).all() or not np.isfinite(y[t]):
            continue
        Xs.append(win); ys.append(y[t]); ts.append(t)
    if not Xs:
        return (np.empty((0, seq_len, Z.shape[1]), np.float32),
                np.empty((0,), np.float32), np.empty((0,), int))
    return np.asarray(Xs, np.float32), np.asarray(ys, np.float32), np.asarray(ts, int)


def train_lstm_regressor(Z_train, y_train, train_idx, Z_eval, y_eval, eval_idx, seq_len,
                         hidden_size, num_layers, dropout, lr, epochs, device,
                         train_forbid_boundaries=(), eval_forbid_boundaries=(),
                         batch_size=256, seed=0, weight_decay=1e-5,
                         grad_clip=1.0, fusion_mode="direct",
                         base_cell_train=None, base_perue_train=None,
                         base_cell_eval=None, base_perue_eval=None):
    """Train the LSTM regressor and predict the evaluation slots.

    Cell-LSTM calls it with its feature vectors and fusion_mode="direct". Hybrid-LSTM
    calls it with fusion vectors and one of the three fusion methods:

      direct    y_hat = f(sequence)
      residual  y_hat = cell[t] + f(sequence)
      gated     w = sigmoid(f(sequence)); y_hat = w * cell[t] + (1 - w) * perue[t]

    For residual and gated fusion the branch estimates are passed on the occupancy scale,
    aligned to the last slot of each sequence. The gated network is trained through the
    combined estimate; it has no target weight.

    Inputs are standardized with the mean and population standard deviation of the finite
    training rows (standard deviation at least 1e-6). Training sequences do not cross
    train_forbid_boundaries. Evaluation sequences read Z_eval, which comes from one model
    fitted on the whole training interval, so they may reach back into it. Loss:
    smooth-L1. Optimizer: Adam with weight decay 1e-5, gradient clipping at norm 1.0,
    batch size 256, shuffled mini-batches.

    Returns (predictions as an array of len(y_eval) with NaN where no sequence exists,
    MAE over the predicted slots)."""
    if not _TORCH:
        raise RuntimeError("torch not available")
    if fusion_mode != "direct":
        assert base_cell_train is not None and base_perue_train is not None, \
            "residual/gated fusion needs base_cell/base_perue for the train windows"
        assert base_cell_eval is not None and base_perue_eval is not None, \
            "residual/gated fusion needs base_cell/base_perue for the eval windows"
    torch.manual_seed(seed); np.random.seed(seed)
    # standardization statistics from the finite training rows
    fin = np.isfinite(Z_train).all(axis=1)
    tr_rows = [t for t in train_idx if t < len(Z_train) and fin[t]]
    mu = Z_train[tr_rows].mean(axis=0) if tr_rows else np.zeros(Z_train.shape[1])
    sd = np.maximum(Z_train[tr_rows].std(axis=0) if tr_rows else 1.0, 1e-6)
    Zt = (Z_train - mu) / sd
    Ze = (Z_eval - mu) / sd
    Xtr, ytr, ttr = make_windows(Zt, y_train, train_idx, seq_len, train_forbid_boundaries)
    Xev, yev, tev = make_windows(Ze, y_eval, eval_idx, seq_len, eval_forbid_boundaries)
    if len(Xtr) == 0 or len(Xev) == 0:
        return np.full(len(y_eval), np.nan), float("nan")
    dev = torch.device(device)
    model = SeqLSTMRegressor(Z_train.shape[1], hidden_size, num_layers, dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = torch.nn.SmoothL1Loss()

    def _gather(arr, idx):
        return None if arr is None else torch.tensor(np.asarray(arr, np.float32)[idx])

    # branch estimates at the last slot of each sequence
    ctr = _gather(base_cell_train, ttr); ptr = _gather(base_perue_train, ttr)
    cev = np.asarray(base_cell_eval, np.float32)[tev] if base_cell_eval is not None else None
    pev = np.asarray(base_perue_eval, np.float32)[tev] if base_perue_eval is not None else None
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr)         # kept on the CPU
    N = len(Xtr_t)
    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            b = perm[i:i + batch_size]
            xb = Xtr_t[b].to(dev); yb = ytr_t[b].to(dev)
            opt.zero_grad()
            raw = model(xb)
            if fusion_mode == "direct":
                yhat = raw
            elif fusion_mode == "residual":
                yhat = ctr[b].to(dev) + raw
            else:                                                # gated
                w = torch.sigmoid(raw)
                yhat = w * ctr[b].to(dev) + (1.0 - w) * ptr[b].to(dev)
            loss = crit(yhat, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            opt.step()
    # prediction in chunks of 4,096 sequences
    model.eval()
    preds = np.empty(len(Xev), dtype=np.float32)
    Xev_t = torch.tensor(Xev)
    with torch.no_grad():
        for i in range(0, len(Xev_t), 4096):
            raw = model(Xev_t[i:i + 4096].to(dev))
            if fusion_mode == "direct":
                out = raw.cpu().numpy()
            elif fusion_mode == "residual":
                out = cev[i:i + 4096] + raw.cpu().numpy()
            else:
                w = torch.sigmoid(raw).cpu().numpy()
                out = blend(cev[i:i + 4096], pev[i:i + 4096], w)
            preds[i:i + 4096] = out
    # eval_idx and tev are slot indices into the full-length y_eval
    full = np.full(len(y_eval), np.nan)
    full[tev] = preds
    mae = mean_absolute_error(yev, preds)
    return full, float(mae)


# ======================================================================================
# PerUE-LSTM: sequence classifier over the 60-s feature vectors of one track
# ======================================================================================
# The per-UE features at slot t depend on the history of the track up to t. The observed
# events are therefore replayed once, with the track update of estimation/per_ue.py, and
# the feature vector of every eligible track is recorded at every sampling slot. A sequence
# is built from consecutive recorded vectors of the same track. It does not span an
# interval during which the track was excluded by the observation timeout.

class PerUESnapshots:
    """Recorded per-UE feature vectors on the sampling grid.

    feats[pid]    float32 [n, F]   feature vectors at the sampling slots where the track was eligible
    labels[pid]   int8    [n]      presence label at those slots
    steps[pid]    int     [n]      index of each of those slots in sample_times; a gap
                                   means the track was excluded in between
    sample_times  int     [K]      slot of every sampling step
    """
    def __init__(self, feats, labels, steps, sample_times, n_feat):
        self.feats = feats
        self.labels = labels
        self.steps = steps
        self.sample_times = np.asarray(sample_times, dtype=int)
        self.n_feat = int(n_feat)

    @staticmethod
    def _run_start(steps, j, seq_len):
        """First index of the run of consecutive sampling steps that ends at j, at most
        seq_len steps back."""
        lo = j
        while lo > 0 and steps[lo] - steps[lo - 1] == 1 and (j - lo + 1) < seq_len:
            lo -= 1
        return lo

    @staticmethod
    def _window_from(feats_pid, lo, j, seq_len):
        """Sequence feats_pid[lo:j+1]. When it is shorter than seq_len, its earliest vector
        is repeated to fill the preceding steps."""
        win = feats_pid[lo:j + 1]
        if len(win) < seq_len:
            pad = np.repeat(win[:1], seq_len - len(win), axis=0)
            win = np.concatenate([pad, win], axis=0)
        return win

    def positions(self, seq_len: int):
        """Index arrays with one entry per recorded (track, sampling step): the track, the
        start lo and the end j of its sequence, the sampling step and the presence label.
        The sequences themselves are built when a batch is loaded."""
        pids, los, js, ks, labs = [], [], [], [], []
        for pid, sn in self.feats.items():
            st = self.steps[pid]; lab = self.labels[pid]
            for j in range(len(st)):
                lo = self._run_start(st, j, seq_len)
                pids.append(pid); los.append(lo); js.append(j)
                ks.append(int(st[j])); labs.append(int(lab[j]))
        return (np.asarray(pids, int), np.asarray(los, int), np.asarray(js, int),
                np.asarray(ks, int), np.asarray(labs, np.int8))


def build_perue_snapshots(ue_events, ue_meta, horizon, subsample, prune_elapsed,
                          cell_context_fn) -> PerUESnapshots:
    """Replay the observed setups and releases over range(0, horizon, subsample) and
    record, at every sampling slot, the feature vector and the presence label of every
    eligible track. Tracks, eligibility and labels are the same as in
    per_ue.build_perue_xgb."""
    all_events = [(t, pid, et) for pid, evs in ue_events.items()
                  for t, et in evs if et in ("connect", "disconnect")]
    all_events.sort(key=event_key_with_pid)       # a release before a setup in the same slot
    sample_times = list(range(0, int(horizon), subsample))
    tracks: dict[int, UETrack] = {}
    feats: dict[int, list] = {}
    labels: dict[int, list] = {}
    steps: dict[int, list] = {}
    ev_idx = 0
    for k, t in enumerate(sample_times):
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
            feats.setdefault(pid, []).append(per_ue_features_extended(tr, t, ctx))
            labels.setdefault(pid, []).append(label)
            steps.setdefault(pid, []).append(k)
    n_feat = 0
    feats_np, labels_np, steps_np = {}, {}, {}
    for pid in feats:
        arr = np.asarray(feats[pid], dtype=np.float32)
        n_feat = arr.shape[1]
        feats_np[pid] = arr
        labels_np[pid] = np.asarray(labels[pid], dtype=np.int8)
        steps_np[pid] = np.asarray(steps[pid], dtype=int)
    return PerUESnapshots(feats_np, labels_np, steps_np, sample_times, n_feat)


def _train_feature_stats(snaps: PerUESnapshots, boundary_slot: int):
    """Feature means and population standard deviations (at least 1e-6) over the recorded
    vectors whose sampling slot precedes boundary_slot. They are computed from the
    recorded vectors before any sequence is padded or built."""
    rows = []
    for pid, sn in snaps.feats.items():
        m = snaps.sample_times[snaps.steps[pid]] < boundary_slot
        if m.any():
            rows.append(sn[m])
    if not rows:
        F = snaps.n_feat
        return np.zeros(F, np.float32), np.ones(F, np.float32)
    allr = np.concatenate(rows, axis=0)
    return (allr.mean(axis=0).astype(np.float32),
            np.maximum(allr.std(axis=0), 1e-6).astype(np.float32))


if _TORCH:
    class PerUELSTMClassifier(nn.Module):
        """Same architecture as SeqLSTMRegressor. The output is the logit of the presence
        probability."""
        def __init__(self, input_size, hidden_size=64, num_layers=1, dropout=0.0):
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                                num_layers=num_layers,
                                dropout=dropout if num_layers > 1 else 0.0,
                                batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(32, 1))

        def forward(self, x):
            seq, _ = self.lstm(x)
            return self.head(seq[:, -1, :]).squeeze(-1)   # logit

    class PerUESequenceDataset(torch.utils.data.Dataset):
        """Builds one standardized sequence per position when it is requested, so the
        full [N, seq_len, F] array is never held in memory. An item is
        (sequence [seq_len, F] float32, sampling step int64, label float32)."""
        def __init__(self, snaps, pids, los, js, ks, labs, seq_len, mu, sd):
            self.feats = snaps.feats
            self.pids = pids; self.los = los; self.js = js
            self.ks = ks; self.labs = labs; self.seq_len = int(seq_len)
            self.mu = np.asarray(mu, np.float32); self.sd = np.asarray(sd, np.float32)

        def __len__(self):
            return len(self.pids)

        def __getitem__(self, i):
            win = PerUESnapshots._window_from(self.feats[int(self.pids[i])],
                                              int(self.los[i]), int(self.js[i]), self.seq_len)
            win = ((win - self.mu) / self.sd).astype(np.float32)
            return win, np.int64(self.ks[i]), np.float32(self.labs[i])


def _steps_to_full(per_step_count: np.ndarray, sample_times: np.ndarray,
                   total_time: int) -> np.ndarray:
    """One value per sampling step to one value per slot: each estimate is held until the
    next update."""
    full = np.zeros(total_time, dtype=np.float32)
    K = len(sample_times)
    for k in range(K):
        t0 = int(sample_times[k])
        t1 = int(sample_times[k + 1]) if k + 1 < K else total_time
        full[t0:t1] = per_step_count[k]
    return full


def _perue_lstm_counts(snaps: PerUESnapshots, seq_len: int, train_boundary_slot: int,
                       params: dict, seed: int, device: str, total_time: int,
                       train_batch: int = 1024, eval_batch: int = 4096) -> np.ndarray:
    """Train PerUE-LSTM on the positions whose label slot precedes train_boundary_slot,
    then sum the presence probabilities of the eligible tracks at every sampling step.
    Returns the raw per-UE occupancy estimate for every slot.

    Loss: unweighted binary cross-entropy. Optimizer: Adam with weight decay 1e-5,
    gradient clipping at norm 1.0, batch size 1,024, shuffled mini-batches. A sequence may
    hold feature vectors from before the boundary; labels at or after it are not used.
    The estimate is zero when the training positions hold only one label value."""
    if not _TORCH:
        raise RuntimeError("torch not available")
    torch.manual_seed(seed); np.random.seed(seed)
    pids, los, js, ks, labs = snaps.positions(seq_len)
    K = len(snaps.sample_times)
    if len(pids) == 0:
        return np.zeros(total_time, dtype=np.float32)
    tpos = snaps.sample_times[ks]                           # label slot of each position
    tr = tpos < train_boundary_slot
    ytr = labs[tr].astype(np.float32)
    if tr.sum() == 0 or ytr.sum() == 0 or ytr.sum() == len(ytr):
        return np.zeros(total_time, dtype=np.float32)
    mu, sd = _train_feature_stats(snaps, train_boundary_slot)
    dev = torch.device(device)
    train_ds = PerUESequenceDataset(snaps, pids[tr], los[tr], js[tr], ks[tr], labs[tr],
                                    seq_len, mu, sd)
    all_ds = PerUESequenceDataset(snaps, pids, los, js, ks, labs, seq_len, mu, sd)
    train_ld = torch.utils.data.DataLoader(train_ds, batch_size=train_batch, shuffle=True)
    all_ld = torch.utils.data.DataLoader(all_ds, batch_size=eval_batch, shuffle=False)
    model = PerUELSTMClassifier(snaps.n_feat, int(params["hidden_size"]),
                                int(params["num_layers"]), float(params["dropout"])).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(params["lr"]), weight_decay=1e-5)
    crit = torch.nn.BCEWithLogitsLoss()
    model.train()
    for _ep in range(int(params["epochs"])):
        for xb, _kb, yb in train_ld:
            xb = xb.to(dev); yb = yb.to(dev)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
    model.eval()
    per_step = np.zeros(K, dtype=np.float32)
    with torch.no_grad():
        for xb, kb, _yb in all_ld:
            probs = torch.sigmoid(model(xb.to(dev))).cpu().numpy()
            np.add.at(per_step, kb.numpy(), probs)          # probability sum per sampling step
    return _steps_to_full(per_step, snaps.sample_times, total_time)


def perue_lstm_predict(ue_events, ue_meta, cell_context_fn, total_time, train_end,
                       params, seed, device, subsample, prune_elapsed) -> np.ndarray:
    """Raw PerUE-LSTM occupancy estimate for every slot of [0, total_time), from a model
    trained on the labels before train_end."""
    snaps = build_perue_snapshots(ue_events, ue_meta, total_time, subsample,
                                  prune_elapsed, cell_context_fn)
    return _perue_lstm_counts(snaps, int(params["seq_len"]), train_end, params, seed,
                              device, total_time)


def oof_perue_lstm(df, mode, dsm, y, train_end, params, seed, device, n_folds=4):
    """Raw OOF PerUE-LSTM estimates R_t on [b_1, train_end); NaN on the first block. The
    cell context, and with it the recorded feature vectors, are built again for every fold
    with the fold's surge threshold."""
    b = _fold_bounds(train_end, n_folds)
    oof = np.full(len(y), np.nan, dtype=np.float32)
    ev, mt = dsm["events"], dsm["meta"]
    sub, prune = dsm["subsample"], dsm["prune"]
    for i in range(1, n_folds):
        tr_end, pr_end = b[i], b[i + 1]
        fold_ctx = make_cell_context_fn(df, mode=mode, train_end=tr_end,
                                        wave_period=dsm["wave_period"], feat=dsm["feat"])
        snaps = build_perue_snapshots(ev, mt, len(y), sub, prune, fold_ctx)
        full = _perue_lstm_counts(snaps, int(params["seq_len"]), tr_end, params, seed,
                                  device, len(y))
        oof[tr_end:pr_end] = full[tr_end:pr_end]
    return oof


# ======================================================================================
# search spaces of the fusion stage (Table S5); fusion_mode is sampled by the caller
# ======================================================================================
def sample_hybrid_xgb(trial) -> dict:
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
        max_depth=trial.suggest_int("max_depth", 2, 5),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        min_child_weight=trial.suggest_int("min_child_weight", 3, 15),
        subsample=trial.suggest_float("subsample", 0.7, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
        n_jobs=int(os.environ.get("LTE_XGB_JOBS", 4)),
        tree_method="hist", verbosity=0,
    )


def sample_hybrid_lstm(trial) -> dict:
    return dict(
        seq_len=trial.suggest_categorical("seq_len", [30, 60, 120, 300]),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        num_layers=trial.suggest_int("num_layers", 1, 2),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        lr=trial.suggest_float("lr", 1e-3, 1e-2, log=True),
        epochs=trial.suggest_int("epochs", 15, 60, step=15),
    )
