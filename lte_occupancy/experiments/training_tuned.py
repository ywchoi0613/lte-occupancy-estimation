"""
experiments/training_tuned.py: one seed of the evaluation under varying conditions.

A condition is a configuration (config/defaults.py, selected through environment variables
and the RRC inactivity timer). For one seed of a condition this module simulates the
trace, fits the estimators of the requested families on its first `train_ratio` (0.8) and
evaluates them on the rest:

    Cell_XGB   PerUE_XGB   Hybrid_XGB
    Cell_LSTM  PerUE_LSTM  Hybrid_LSTM

The hyperparameters are the selected configurations of the search and stay fixed across
conditions; the models are fitted separately for each condition, seed and view. The
estimator is assembled as in the held-out evaluation (tuning.base_preds_for and
tuning.fit_predict_hybrid).

run_one_seed_tuned returns (results, preds, extras): the errors of one seed, the
per-slot estimates and the records that experiments/runner.py writes next to them.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace

import numpy as np
try:
    import torch
    _TORCH = True
except Exception:                      # the XGB family runs without torch
    torch = None
    _TORCH = False
from sklearn.metrics import mean_absolute_error

from ..config.schema import ExperimentConfig
from . import tuning as TU


def _load_params(params_dir, study_prefix, base_study_prefix, branches):
    """Selected configurations of the given branches and the paths of their files."""
    sel = {br: TU.load_params(params_dir, study_prefix, base_study_prefix, br)
           for br in branches}
    paths = {br: str(TU.param_path(params_dir, study_prefix, base_study_prefix, br))
             for br in branches}
    return sel, paths


def _build_extras(ds, manifests, params_dir, study_prefix, base_study_prefix,
                  train_ratio, sel, param_files):
    """Records of one run: hashes of the simulated trace and of the per-UE records, and
    the selected configurations with the SHA-256 of their files."""
    sim, truth_df, df = ds["sim"], ds["truth_df"], ds["df"]

    def _chash(o):
        return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def _dfhash(d):
        return hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()[:16]

    def _filesha(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for ch in iter(lambda: f.read(65536), b""):
                h.update(ch)
        return h.hexdigest()

    # setups, releases and departures of every UE, as the simulator recorded them
    physical = {pid: [(t, et) for t, et in evs if et in ("connect", "disconnect", "gt_exit")]
                for pid, evs in sim.ue_events.items()}
    truth_hashes = {
        "truth_dataframe": _dfhash(truth_df),       # simulated counts and ground truth
        "physical_ue_events": _chash(physical),
        "ue_meta": _chash(sim.ue_meta),             # classes, arrival and departure slots
        "mode_b_dataframe": _dfhash(df),            # with the over-the-air columns added
    }
    return {"trace": df, "manifests": manifests, "truth_hashes": truth_hashes,
            "params_dir": str(params_dir), "study_prefix": study_prefix,
            "base_study_prefix": base_study_prefix or study_prefix,
            "train_ratio": train_ratio,
            "parameter_hashes": {br: _chash(p) for br, p in sel.items()},
            "selected_params": sel, "param_files": param_files,
            "param_file_sha256": {br: _filesha(p) for br, p in param_files.items()}}


def run_one_seed_tuned(seed: int, timer: int, modes, cfg: ExperimentConfig, device,
                       params_dir, study_prefix: str, train_ratio: float = 0.8,
                       base_study_prefix: str | None = None, families=None,
                       verbose: bool = True):
    np.random.seed(seed); random.seed(seed)
    if _TORCH:
        torch.manual_seed(seed)
    modes = tuple(modes)
    # the RRC inactivity timer of the condition goes into the configuration
    cfg = replace(cfg, simulation=replace(cfg.simulation,
                  rrc=replace(cfg.simulation.rrc, inactivity_timer_s=float(timer))))

    fams = tuple(families) if families else tuple(TU.FAMILIES)
    unknown = set(fams) - set(TU.FAMILIES)
    if unknown:
        raise ValueError(f"unknown estimator family/families {sorted(unknown)}; "
                         f"valid: {list(TU.FAMILIES)}")
    fams = tuple(f for f in TU.FAMILIES if f in fams)
    need = tuple(br for f in fams for br in TU.FAMILIES[f][1:])
    sel, param_files = _load_params(params_dir, study_prefix, base_study_prefix, need)

    # trace of the condition: first train_ratio for training, the rest for testing
    ratios = (float(train_ratio), 0.0, 1.0 - float(train_ratio))
    ds = TU.build_dataset(seed=seed, modes=modes, horizon=None, ratios=ratios, cfg=cfg,
                          return_provenance=True)
    df, y, T, te = ds["df"], ds["y"], ds["T"], ds["train_end"]
    te_sl = slice(te, T); y_te = y[te_sl]
    obs_a, obs_b = ds["obs_a"], ds["obs_b"]

    # the first OOF block must hold at least one full one-second LSTM sequence
    max_slot_seq = max((int(sel[b].get("seq_len", 0))
                        for b in ("cell_lstm", "hybrid_lstm") if b in sel), default=0)
    if round(te / TU.N_FOLDS) < max_slot_seq:
        raise ValueError(
            f"training interval too short for the OOF procedure: train_end={te} (first "
            f"block about {round(te / TU.N_FOLDS)} slots) < LSTM seq_len={max_slot_seq}. "
            f"Use a longer trace or a larger --train-ratio.")

    if verbose:
        print(f"\n[Seed {seed}, timer={timer}s, modes={list(modes)}] "
              f"mean_present={df['n_present'].mean():.0f}  train_end={te}/{T}")

    # mean occupancy over the test interval: the denominator of the NMAE
    mean_present_test = float(np.mean(y_te))
    results = {"seed": seed, "timer": timer,
               "mean_present": float(df["n_present"].mean()),
               "mean_present_test": mean_present_test,
               "mean_connected": float(df["n_connected"].mean())}

    def _put(name: str, mae: float):
        """Test MAE of an estimator and its NMAE = MAE / mean test-interval occupancy."""
        results[name] = float(mae)
        results[f"{name}_nmae"] = (float(mae) / mean_present_test
                                   if np.isfinite(mae) and mean_present_test > 0 else float("nan"))

    preds = {"t": df["t"].values, "y": y, "n_connected": df["n_connected"].values,
             "n_connected_b": df["n_connected_b"].values, "split_idx": te}
    manifests = {}

    for mode in modes:
        observer = obs_a if mode == "A" else obs_b
        if mode == "B":
            # the over-the-air Cell-LSTM input must hold the connected-UE count after
            # C-DRX misses in its n_connected column
            cols = ds[mode]["X_cell_lstm_columns"]
            idx = cols.index("n_connected")
            if not np.allclose(ds[mode]["X_cell_lstm"][:, idx], df["n_connected_b"].values):
                raise RuntimeError("the over-the-air Cell-LSTM input does not hold "
                                   "n_connected_b in its n_connected column")
        raw_set = set(observer.feature_columns)
        xgb_cols = ds[mode]["X_cell_columns"]
        manifests[mode] = {
            "raw_features": list(observer.feature_columns), "n_raw": len(observer.feature_columns),
            "derived_features": [c for c in xgb_cols if c not in raw_set],
            "n_cell_xgb": int(ds[mode]["X_cell"].shape[1]),
            "n_cell_lstm": int(ds[mode]["X_cell_lstm"].shape[1]),
        }
        for family in fams:
            FAM, cb, pb, hb = TU.FAMILIES[family]
            bp = TU.base_preds_for(ds, mode, family, sel[cb], sel[pb], device)
            _put(f"Cell_{FAM}_{mode}", TU.interval_mae(y, bp["full_cell"], te_sl, np.float64))
            _put(f"PerUE_{FAM}_{mode}", TU.interval_mae(y, bp["full_perue"], te_sl, np.float64))
            preds[f"Cell_{FAM}_{mode}"] = bp["full_cell"]
            preds[f"PerUE_{FAM}_{mode}"] = bp["full_perue"]
            hp = np.asarray(TU.fit_predict_hybrid(bp, sel[hb], family, te_sl, device, seed),
                            np.float64)
            fm = np.isfinite(hp)
            if not fm.any():
                raise RuntimeError(f"Hybrid_{FAM}_{mode} produced no finite test "
                                   f"prediction (seed {seed}).")
            _put(f"Hybrid_{FAM}_{mode}", float(mean_absolute_error(y_te[fm], hp[fm])))
            hyb_full = np.full(T, np.nan); hyb_full[te_sl] = hp
            preds[f"Hybrid_{FAM}_{mode}"] = hyb_full
        if verbose:
            shown = " | ".join(
                " ".join(f"{stem}_{TU.FAMILIES[f][0]}="
                         f"{results[f'{stem}_{TU.FAMILIES[f][0]}_{mode}']:.2f}"
                         for stem in ("Cell", "PerUE", "Hybrid"))
                for f in fams)
            print(f"  view {mode}: {shown}")

    results["families"] = ",".join(fams)     # which estimators this row holds
    extras = _build_extras(ds, manifests, params_dir, study_prefix, base_study_prefix,
                           float(train_ratio), sel, param_files)
    return results, preds, extras
