"""Tests of the feature construction and of the estimator parts that need no training."""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from lte_occupancy.config.defaults import build_config
from lte_occupancy.estimation import fusion as FU
from lte_occupancy.estimation.per_ue import UETrack, _apply_event
from lte_occupancy.experiments import tuning as TU
from lte_occupancy.features.per_ue import per_ue_features_extended


@pytest.fixture(scope="module")
def dataset():
    saved = {k: v for k, v in os.environ.items() if k.startswith("LTE_")}
    os.environ.update(LTE_TOTAL_TIME="3000", LTE_WARMUP_SLOTS="600", LTE_SCALE_PROFILE="small")
    try:
        return TU.build_dataset(seed=7, modes=("A", "B"), ratios=(0.8, 0.0, 0.2))
    finally:
        for k in [k for k in os.environ if k.startswith("LTE_")]:
            del os.environ[k]
        os.environ.update(saved)


def test_split():
    assert TU.temporal_split(432_000, (0.6, 0.2, 0.2)) == (259_200, 345_600)
    assert TU.temporal_split(432_000, (0.8, 0.0, 0.2)) == (345_600, 345_600)
    assert FU._fold_bounds(345_600, 4) == [0, 86_400, 172_800, 259_200, 345_600]


def test_input_sizes(dataset):
    """21 and 8 raw aggregate inputs; four Cell-LSTM entries per raw column."""
    a, b = dataset["A"], dataset["B"]
    assert a["X_cell_columns"][:21] == list(build_config().observation.mode_a_features)
    assert b["X_cell_columns"][:8] == list(build_config().observation.mode_b_features)
    assert a["X_cell"].shape == (3000, 1870) and b["X_cell"].shape == (3000, 946)
    assert a["X_cell_lstm"].shape[1] == 84 and b["X_cell_lstm"].shape[1] == 32
    assert np.isfinite(a["X_cell"]).all() and np.isfinite(b["X_cell"]).all()


def test_over_the_air_inputs_use_the_observed_connected_count(dataset):
    df, b = dataset["df"], dataset["B"]
    idx = b["X_cell_lstm_columns"].index("n_connected")
    assert np.allclose(b["X_cell_lstm"][:, idx], df["n_connected_b"].values)
    assert np.allclose(b["X_cell"][:, 0], df["n_connected_b"].values)
    assert b["ctx"](100)["n_connected_t"] == float(df["n_connected_b"].iloc[100])
    assert dataset["A"]["ctx"](100)["n_connected_t"] == float(df["n_connected"].iloc[100])


def test_per_ue_input_vector():
    """Order and definitions of Table S2."""
    tr = UETrack(pid=1, first_seen=100)
    for t, et in [(100, "connect"), (130, "disconnect"), (400, "connect"), (410, "disconnect"),
                  (900, "connect")]:
        _apply_event(tr, t, et)
    ctx = {"n_connected_t": 42.0, "surge_flag": 1.0, "t_sin": 0.5, "t_cos": -0.5}
    v = per_ue_features_extended(tr, 1100, ctx)
    assert len(v) == 13
    assert v[0] == 200                       # since the setup at 900
    assert v[1] == 1.0                       # observed as connected
    assert v[2] == 3                         # three observed connections
    assert v[3] == pytest.approx(20.0)       # mean of 30 and 10
    assert v[4] == pytest.approx(3 / 1000 * 1000)
    assert v[5] == 0.0                       # constant entry
    assert v[6] == pytest.approx(40 / 1000)  # completed connection time over track age
    assert v[7] == 1000                      # track age
    assert v[8] == pytest.approx(10.0)       # population SD of 30 and 10
    assert v[9:] == [42.0, 1.0, 0.5, -0.5]


def test_track_age_has_a_minimum_of_one_slot():
    tr = UETrack(pid=1, first_seen=50)
    _apply_event(tr, 50, "connect")
    v = per_ue_features_extended(tr, 50, {"n_connected_t": 0, "surge_flag": 0,
                                          "t_sin": 0, "t_cos": 1})
    assert v[7] == 1 and v[4] == 1000 and v[3] == 0.0 and v[8] == 0.0


def test_fusion_vector(dataset):
    """Order of Table S4; the paging-response rate is zero over the air."""
    y, df = dataset["y"], dataset["df"]
    cell, perue = y * 0.9 + 3, y * 1.05 - 2
    za = FU.build_fusion_features(cell, perue, df, "A")
    zb = FU.build_fusion_features(cell, perue, df, "B")
    assert list(za.columns) == [
        "cell_pred", "perue_pred", "pred_diff", "pred_absdiff", "pred_ratio",
        "conn_obs", "conn_delta", "conn_std_w0", "conn_std_w1", "release_obs",
        "new_conn", "paging_resp_rate", "cell_pred_ma", "perue_pred_ma"]
    assert list(zb.columns) == list(za.columns)
    assert np.allclose(za["pred_diff"], perue - cell, atol=1e-3)
    assert np.allclose(za["conn_obs"], df["n_connected"]) and np.allclose(zb["conn_obs"], df["n_connected_b"])
    assert np.allclose(zb["release_obs"], df["n_release_inferred"])
    assert np.allclose(zb["new_conn"], df["n_rrc_setup_complete"])
    assert (zb["paging_resp_rate"] == 0).all()
    assert za["conn_delta"].iloc[0] == 0 and (za["conn_std_w0"].iloc[:9] == 0).all()
    assert za["cell_pred_ma"].iloc[0] == pytest.approx(cell[0], rel=1e-6)


def test_gate_target_and_blend():
    y = np.array([10.0, 10.0, 10.0, 10.0])
    cell = np.array([12.0, 8.0, 20.0, 9.0])
    perue = np.array([8.0, 6.0, 14.0, 9.0])
    w = FU.gate_target(y, cell, perue)
    assert w.tolist() == [0.5, 1.0, 0.0, 0.5]     # between, above both, below both, equal
    assert np.allclose(FU.blend(cell, perue, w)[:1], [10.0])
    assert np.allclose(FU.blend(cell, perue, np.array([-1.0, 2.0, 0.25, 0.5])),
                       [8.0, 8.0, 15.5, 9.0])


def test_isotonic_calibration():
    rng = np.random.default_rng(0)
    raw = np.full(400, np.nan)
    raw[100:300] = np.linspace(50, 150, 200)
    y = np.where(np.isfinite(raw), 1.2 * raw + 5 + rng.normal(0, 1, 400), 100.0)
    cal = FU.fit_perue_calibrator(raw, y, 100, 300)
    out = cal(np.array([0.0, 50.0, 100.0, 150.0, 1000.0, np.nan]))
    assert np.all(np.diff(out[:5]) >= 0)                  # nondecreasing
    assert out[0] == out[1] and out[4] == out[3]          # endpoint value outside the range
    assert abs(out[2] - 125.0) < 3.0
    assert np.isnan(out[5])


def test_lstm_sequences_do_not_cross_fold_boundaries():
    Z = np.arange(200, dtype=np.float32).reshape(100, 2)
    y = np.arange(100, dtype=np.float32)
    X, yy, ts = FU.make_windows(Z, y, range(0, 100), 10, forbid_boundaries=(0, 50, 100))
    assert X.shape[1:] == (10, 2)
    assert ts.min() == 9 and not any(50 <= t < 59 for t in ts)
    assert (yy == y[ts]).all() and (X[:, -1, 0] == Z[ts, 0]).all()


def test_per_ue_sequences(dataset):
    d = dataset["A"]
    snaps = FU.build_perue_snapshots(d["events"], d["meta"], dataset["T"], d["subsample"],
                                     d["prune"], d["ctx"])
    assert snaps.n_feat == 13
    assert list(snaps.sample_times[:3]) == [0, 60, 120]
    pids, los, js, ks, labs = snaps.positions(4)
    assert len(pids) == sum(len(v) for v in snaps.feats.values())
    assert ((js - los) <= 3).all() and set(np.unique(labs)) <= {0, 1}
    pid = int(pids[0])
    win = FU.PerUESnapshots._window_from(snaps.feats[pid], 0, 0, 4)
    assert win.shape == (4, 13) and (win == snaps.feats[pid][0]).all()   # padded with the earliest vector
    full = FU._steps_to_full(np.arange(len(snaps.sample_times), dtype=np.float32),
                             snaps.sample_times, dataset["T"])
    assert full[0] == 0 and full[59] == 0 and full[60] == 1 and full[-1] == len(snaps.sample_times) - 1


def test_options_are_folded_into_the_configuration():
    from lte_occupancy.experiments.runner import _effective_config
    eff = _effective_config(build_config(), SimpleNamespace(timer=30, seeds=[7], modes=["B"]))
    assert eff.simulation.rrc.inactivity_timer_s == 30.0
    assert eff.seeds == (7,) and eff.modes == ("B",)


def test_registry_lists_every_configuration_value(tmp_path):
    import csv
    import dataclasses
    from lte_occupancy.config.registry import write_registry_csv

    cfg = build_config()
    path, n = write_registry_csv(cfg, str(tmp_path / "parameter_registry.csv"))
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == n

    def leaves(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from leaves(v, f"{prefix}{k}.")
            else:
                yield f"{prefix}{k}"
    want = set(leaves(dataclasses.asdict(cfg))) - {"name", "seeds", "modes"}
    assert {r["parameter"] for r in rows} == want
