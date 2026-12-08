"""
experiments/tuning.py: datasets, branch models, search spaces and the assembly of the
hybrid estimator.

The hyperparameter search and the held-out evaluation (tune_runner.py) and the evaluation
under varying conditions (training_tuned.py) all use the functions of this module.

Chronological split of a trace of T slots:

    hyperparameter search   60% training | 20% validation | 20% development test
    evaluation              80% training | 20% test

Six estimators in two families, with one hyperparameter study per branch or fusion stage:

    cell_xgb   perue_xgb    -> hybrid_xgb
    cell_lstm  perue_lstm   -> hybrid_lstm

The selected hyperparameters are shared between the network-side view ("A") and the
over-the-air view ("B"); the model parameters are fitted separately for each view.

torch is imported inside estimation/fusion.py only when it is available, so the XGB
branches run without it.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from ..config.defaults import build_config
from ..simulation.engine import Sim
from ..observation.mode_a import ModeAObserver
from ..observation.mode_b import ModeBObserver
from ..features.cell import build_cell_features, build_cell_lstm_features
from ..estimation.per_ue import build_perue_xgb, compute_per_ue, make_cell_context_fn
from ..estimation import fusion as FU

MODES = ("A", "B")
STUDY_TAG = "".join(MODES)        # studies and parameter files end in _AB: one set for both views

BASE_BRANCHES = ("cell_xgb", "perue_xgb", "cell_lstm", "perue_lstm")
HYBRID_BRANCHES = ("hybrid_xgb", "hybrid_lstm")
# family -> (name suffix, cell-level branch, per-UE branch, fusion stage)
FAMILIES = {"xgb": ("XGB", "cell_xgb", "perue_xgb", "hybrid_xgb"),
            "lstm": ("LSTM", "cell_lstm", "perue_lstm", "hybrid_lstm")}
N_FOLDS = 4                       # chronological blocks of the OOF procedure


# --------------------------------------------------------------------------------------
# split and error
# --------------------------------------------------------------------------------------
def temporal_split(total_slots: int, ratios=(0.6, 0.2, 0.2)):
    """(train_end, val_end), both exclusive. The last part starts at val_end."""
    assert abs(sum(ratios) - 1.0) < 1e-9, "ratios must sum to 1"
    train_end = int(round(total_slots * ratios[0]))
    val_end = int(round(total_slots * (ratios[0] + ratios[1])))
    return train_end, val_end


def _masked_mae(y_true, y_pred) -> float:
    """MAE over the finite predictions (an LSTM has no prediction before its first full
    sequence). Returns 1e9 when no prediction is finite, so that the search avoids such a
    configuration."""
    y_pred = np.asarray(y_pred, dtype=np.float64)
    m = np.isfinite(y_pred)
    if not m.any():
        return 1e9
    return float(mean_absolute_error(np.asarray(y_true)[m], y_pred[m]))


def interval_mae(y, full_pred, sl, dtype=None) -> float:
    """MAE over the finite predictions of the slots in sl; NaN when there is none.

    dtype=None keeps the precision of the predictions, which is float32 for Cell-XGB.
    The held-out evaluation uses that, and the evaluation under varying conditions passes
    np.float64. The archived per-seed values were computed this way, so the same Cell-XGB
    error can differ between the two records from the eighth significant digit on."""
    fp = (np.asarray(full_pred) if dtype is None else np.asarray(full_pred, dtype))[sl]
    m = np.isfinite(fp)
    if not m.any():
        return float("nan")
    return float(mean_absolute_error(np.asarray(y)[sl][m], fp[m]))


# --------------------------------------------------------------------------------------
# one simulated trace with the inputs of both observation views
# --------------------------------------------------------------------------------------
def build_dataset(seed: int, modes=MODES, horizon: int | None = None,
                  ratios=(0.6, 0.2, 0.2), cfg=None, return_provenance: bool = False) -> dict:
    """Simulate one trace and build, for every requested view, what the branch models
    need: the Cell-XGB and Cell-LSTM inputs, the per-UE connection histories with their
    presence metadata, the cell context and the split indices.

    The thresholds of the Cell-XGB input and of the cell context are fitted on
    [0, train_end). horizon overrides the recorded length of the configuration.
    return_provenance=True also returns the simulator, the two observers and the simulated
    DataFrame before the over-the-air columns are added (for the trace hashes)."""
    if cfg is None:
        cfg = build_config()
    T = int(horizon or cfg.simulation.time.total_slots)
    sim_cfg = cfg.simulation
    if T != sim_cfg.time.total_slots:
        sim_cfg = replace(sim_cfg, time=replace(sim_cfg.time, total_slots=T))
    train_end, val_end = temporal_split(T, ratios)

    np.random.seed(seed); random.seed(seed)
    sim = Sim(seed=seed, cfg=sim_cfg, rrc_timer=sim_cfg.rrc.inactivity_timer_s)
    df = sim.run()
    assert len(df) == T, f"simulation length mismatch: {len(df)} != {T}"
    obs_a = ModeAObserver(cfg.observation)
    obs_b = ModeBObserver(cfg.observation, seed=seed)
    truth_df = df.copy() if return_provenance else None
    df = obs_b.annotate(df)                      # adds n_release_inferred and n_connected_b
    y = df["n_present"].values.astype(np.float32)

    base_events, base_meta = sim.ue_events, sim.ue_meta
    b_events, b_meta = obs_b.observe_ue_events(base_events, base_meta, total_time=T)

    wave_period = cfg.simulation.arrival.diurnal_period_slots
    rolling = cfg.simulation.time.rolling_windows
    out = {"seed": seed, "T": T, "train_end": train_end, "val_end": val_end, "y": y,
           "df": df}
    if return_provenance:
        out["sim"] = sim; out["obs_a"] = obs_a; out["obs_b"] = obs_b; out["truth_df"] = truth_df
    for mode in modes:
        observer = obs_a if mode == "A" else obs_b
        bs = observer.feature_columns
        ev, mt = (base_events, base_meta) if mode == "A" else (b_events, b_meta)
        ctx = make_cell_context_fn(df, mode=mode, train_end=train_end,
                                   wave_period=wave_period, feat=cfg.features)
        cell_feat = build_cell_features(df, mode, bs, train_end=train_end,
                                        wave_period=wave_period, rolling_windows=rolling,
                                        feat=cfg.features)
        cell_feat_lstm = build_cell_lstm_features(df, mode, bs)
        out[mode] = {
            "X_cell": cell_feat.values.astype(np.float32),            # Cell-XGB input
            "X_cell_lstm": cell_feat_lstm.values.astype(np.float32),  # Cell-LSTM input
            "X_cell_columns": list(cell_feat.columns),
            "X_cell_lstm_columns": list(cell_feat_lstm.columns),
            "events": ev, "meta": mt, "ctx": ctx,
            "subsample": cfg.model.per_ue.subsample,
            "prune": cfg.model.per_ue.prune_elapsed,
            # needed to build the features again for every OOF fold
            "bs": bs, "rolling": rolling, "wave_period": wave_period, "feat": cfg.features,
        }
    return out


# --------------------------------------------------------------------------------------
# branch models: fit on [0, train_end), estimate for every slot of the trace
# --------------------------------------------------------------------------------------
def predict_cell_xgb(ds_mode: dict, y: np.ndarray, train_end: int, params: dict, seed: int):
    X = ds_mode["X_cell"]
    m = XGBRegressor(**params, random_state=seed)
    m.fit(X[:train_end], y[:train_end])
    return m.predict(X)


def predict_perue_xgb(ds_mode: dict, T: int, train_end: int, clf_params: dict, seed: int):
    """Raw PerUE-XGB occupancy estimate."""
    clf = build_perue_xgb(ds_mode["events"], ds_mode["meta"], train_end, seed=seed,
                          xgb_clf_params=clf_params, subsample=ds_mode["subsample"],
                          prune_elapsed=ds_mode["prune"], cell_context_fn=ds_mode["ctx"])
    return compute_per_ue(ds_mode["events"], clf, T, subsample=ds_mode["subsample"],
                          prune_elapsed=ds_mode["prune"], cell_context_fn=ds_mode["ctx"])


def predict_cell_lstm(ds_mode: dict, y: np.ndarray, train_end: int, params: dict,
                      seed: int, device: str):
    """Cell-LSTM estimate; NaN before the first full input sequence."""
    X = ds_mode["X_cell_lstm"]
    T = len(y)
    full, _ = FU.train_lstm_regressor(
        Z_train=X, y_train=y, train_idx=range(0, train_end),
        Z_eval=X, y_eval=y, eval_idx=range(0, T),
        device=device, seed=seed, train_forbid_boundaries=(),
        eval_forbid_boundaries=(), **FU._lstm_reg_kwargs(params))
    return full


def predict_perue_lstm(ds_mode: dict, T: int, train_end: int, params: dict,
                       seed: int, device: str):
    """Raw PerUE-LSTM occupancy estimate."""
    return FU.perue_lstm_predict(
        ds_mode["events"], ds_mode["meta"], ds_mode["ctx"], total_time=T,
        train_end=train_end, params=params, seed=seed, device=device,
        subsample=ds_mode["subsample"], prune_elapsed=ds_mode["prune"])


def predict_branch(branch: str, ds: dict, mode: str, params: dict, device=None):
    """Estimate of one cell-level or per-UE branch for one view of a dataset."""
    y, T, te, seed = ds["y"], ds["T"], ds["train_end"], ds["seed"]
    if branch == "cell_xgb":
        return predict_cell_xgb(ds[mode], y, te, params, seed)
    if branch == "perue_xgb":
        return predict_perue_xgb(ds[mode], T, te, params, seed)
    if branch == "cell_lstm":
        return predict_cell_lstm(ds[mode], y, te, params, seed, device)
    if branch == "perue_lstm":
        return predict_perue_lstm(ds[mode], T, te, params, seed, device)
    raise ValueError(f"unknown branch {branch!r}")


# --------------------------------------------------------------------------------------
# search spaces of the cell-level and per-UE branches (Table S5)
# --------------------------------------------------------------------------------------
def sample_xgb_reg(trial) -> dict:
    """Cell-XGB."""
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
        max_depth=trial.suggest_int("max_depth", 2, 8),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 15),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
        n_jobs=int(os.environ.get("LTE_XGB_JOBS", 4)),
        tree_method="hist", verbosity=0,
    )


def sample_xgb_clf(trial) -> dict:
    """PerUE-XGB."""
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
        max_depth=trial.suggest_int("max_depth", 2, 8),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 15),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
        n_jobs=int(os.environ.get("LTE_XGB_JOBS", 4)),
        tree_method="hist", verbosity=0,
    )


def sample_cell_lstm(trial) -> dict:
    """Cell-LSTM; seq_len in one-second steps."""
    return dict(
        seq_len=trial.suggest_categorical("seq_len", [10, 30, 60, 120]),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        num_layers=trial.suggest_int("num_layers", 1, 2),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        lr=trial.suggest_float("lr", 5e-4, 1e-2, log=True),
        epochs=trial.suggest_int("epochs", 15, 60, step=15),
    )


def sample_perue_lstm(trial) -> dict:
    """PerUE-LSTM; seq_len in 60-s steps."""
    return dict(
        seq_len=trial.suggest_categorical("seq_len", [4, 8, 12, 20]),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64]),
        num_layers=trial.suggest_int("num_layers", 1, 2),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        lr=trial.suggest_float("lr", 5e-4, 1e-2, log=True),
        epochs=trial.suggest_int("epochs", 15, 45, step=15),
    )


SAMPLERS = {"cell_xgb": sample_xgb_reg, "perue_xgb": sample_xgb_clf,
            "cell_lstm": sample_cell_lstm, "perue_lstm": sample_perue_lstm}


def objective_base(trial, datasets, modes, branch: str, device=None) -> float:
    """Selection objective of a cell-level or per-UE branch: validation MAE averaged over
    the development seeds and the views. For a per-UE branch it is the MAE of the raw
    occupancy estimate."""
    params = SAMPLERS[branch](trial)
    maes = []
    for ds in datasets:
        for mode in modes:
            pred = predict_branch(branch, ds, mode, params, device)
            sl = slice(ds["train_end"], ds["val_end"])
            maes.append(_masked_mae(ds["y"][sl], pred[sl]))
    return float(np.mean(maes))


# --------------------------------------------------------------------------------------
# selected configurations (best_<study>.json files written by tune_runner.py)
# --------------------------------------------------------------------------------------
def param_path(params_dir, study_prefix: str, base_study_prefix: str | None,
               branch: str) -> Path:
    """Parameter file of one branch. The four cell-level and per-UE studies are stored
    under base_study_prefix and the two fusion-stage studies under study_prefix
    (s3c5 and s3c5_cal in the reported experiments)."""
    prefix = study_prefix if branch in HYBRID_BRANCHES else (base_study_prefix or study_prefix)
    return Path(params_dir) / f"best_{prefix}_{branch}_{STUDY_TAG}.json"


def load_params(params_dir, study_prefix: str, base_study_prefix: str | None,
                branch: str) -> dict:
    """Selected hyperparameters of one branch. A missing file is an error: no default
    configuration takes its place."""
    p = param_path(params_dir, study_prefix, base_study_prefix, branch)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing selected configuration {p} (branch={branch}). Run the hyperparameter "
            f"search for this branch first.")
    return dict(json.load(open(p))["params"])


# --------------------------------------------------------------------------------------
# hybrid estimator: branch estimates, calibration, fusion vectors, gate
# --------------------------------------------------------------------------------------
def base_preds_for(ds, mode, family, cell_params, perue_params, device, n_folds=N_FOLDS):
    """Branch estimates and fusion vectors of one view of a dataset, for the XGB or the
    LSTM family.

    Both branches are fitted on [0, train_end) and estimate the whole trace, and both
    produce OOF estimates on [b1, train_end). The calibration function is fitted on the
    raw OOF per-UE estimates and applied to the raw OOF and the raw full-length per-UE
    estimates. The returned per-UE arrays are calibrated.

      full_cell, full_perue   estimates of the models fitted on the training interval
      oof_cell, oof_perue     C_t and P_t; NaN before b1 and from train_end on
      Z_full, Z_oof           fusion vectors built from the two pairs above
    """
    y, T, te = ds["y"], ds["T"], ds["train_end"]
    if family == "xgb":
        full_cell = predict_cell_xgb(ds[mode], y, te, cell_params, ds["seed"])
        full_perue = predict_perue_xgb(ds[mode], T, te, perue_params, ds["seed"])
        oof_cell = FU.oof_cell_xgb(ds["df"], mode, ds[mode], y, te, cell_params, ds["seed"], n_folds)
        oof_perue = FU.oof_perue_xgb(ds["df"], mode, ds[mode], y, te, perue_params, ds["seed"], n_folds)
    elif family == "lstm":
        full_cell = predict_cell_lstm(ds[mode], y, te, cell_params, ds["seed"], device)
        full_perue = predict_perue_lstm(ds[mode], T, te, perue_params, ds["seed"], device)
        oof_cell = FU.oof_cell_lstm(ds["df"], mode, ds[mode], y, te, cell_params, ds["seed"], device, n_folds)
        oof_perue = FU.oof_perue_lstm(ds["df"], mode, ds[mode], y, te, perue_params, ds["seed"], device, n_folds)
    else:
        raise ValueError(f"unknown family {family!r}")
    b1 = int(round(te * 1 / n_folds))            # end of the first block
    cal = FU.fit_perue_calibrator(oof_perue, y, b1, te)
    full_perue, oof_perue = cal(full_perue), cal(oof_perue)
    Z_oof = FU.build_fusion_features(oof_cell, oof_perue, ds["df"], mode).values
    Z_full = FU.build_fusion_features(full_cell, full_perue, ds["df"], mode).values
    return dict(y=y, T=T, train_end=te, val_end=ds["val_end"], b1=b1,
                full_cell=full_cell, full_perue=full_perue,
                oof_cell=oof_cell, oof_perue=oof_perue,
                Z_oof=Z_oof, Z_full=Z_full)


def fit_predict_hybrid(bp, hyb_params, family, eval_sl, device, seed):
    """Train the gate (or the direct or residual model) on the OOF fusion vectors of
    [b1, train_end) and return the hybrid estimate for the slots of eval_sl.

    hyb_params is a selected fusion-stage configuration including its fusion_mode. The
    training sequences of Hybrid-LSTM stay inside one OOF fold; its evaluation sequences
    may reach back into the training interval."""
    params = dict(hyb_params)
    fusion_mode = params.pop("fusion_mode")
    b1, te = bp["b1"], bp["train_end"]
    if family == "xgb":
        mdl = FU.fit_hybrid_xgb(bp["Z_oof"][b1:te], bp["y"][b1:te], bp["oof_cell"][b1:te],
                                bp["oof_perue"][b1:te], params, seed, fusion_mode)
        return FU.predict_hybrid_xgb(mdl, bp["Z_full"][eval_sl], bp["full_cell"][eval_sl],
                                     bp["full_perue"][eval_sl])
    full, _ = FU.train_lstm_regressor(
        Z_train=bp["Z_oof"], y_train=bp["y"], train_idx=range(b1, te),
        Z_eval=bp["Z_full"], y_eval=bp["y"], eval_idx=range(eval_sl.start, eval_sl.stop),
        device=device, seed=seed, train_forbid_boundaries=FU._fold_bounds(te, N_FOLDS),
        eval_forbid_boundaries=(), fusion_mode=fusion_mode,
        base_cell_train=bp["oof_cell"], base_perue_train=bp["oof_perue"],
        base_cell_eval=bp["full_cell"], base_perue_eval=bp["full_perue"],
        **FU._lstm_reg_kwargs(params))
    return full[eval_sl]
