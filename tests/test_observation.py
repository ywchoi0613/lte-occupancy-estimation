"""Tests of the over-the-air observation model."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from lte_occupancy.config.defaults import build_config
from lte_occupancy.config.schema import ObservationCfg, ReleaseInferenceCfg
from lte_occupancy.simulation.engine import Sim
from lte_occupancy.observation.mode_a import ModeAObserver
from lte_occupancy.observation.mode_b import ModeBObserver
from lte_occupancy.event_order import event_key


def _observer(delay=1.5, std=0.0, drx=0.0, fn=0.0, fp=0.0, seed=0):
    cfg = ObservationCfg(
        mode_a_features=(), mode_b_features=(), drx_miss_prob=drx,
        release_inference=ReleaseInferenceCfg(
            mean_delay_s=float(delay), delay_std_s=float(std),
            false_negative_prob=fn, false_positive_rate=fp))
    return ModeBObserver(cfg, seed=seed)


def _ends_connected(events):
    connected = False
    for (_t, et) in sorted(events, key=event_key):
        if et == "connect":
            connected = True
        elif et == "disconnect":
            connected = False
    return connected


def test_input_columns_of_the_two_views():
    cfg = build_config()
    a = ModeAObserver(cfg.observation).feature_columns
    b = ModeBObserver(cfg.observation, seed=0).feature_columns
    assert len(a) == 21 and len(b) == 8
    assert a[0] == b[0] == "n_connected"
    assert b[-1] == "n_release_inferred" and "n_release_inferred" not in a
    assert set(b) - {"n_release_inferred"} <= set(a)


def test_cdrx_misses_only_lower_the_count():
    n = np.full(5000, 100)
    df = pd.DataFrame({"n_connected": n, "n_release": np.zeros_like(n)})
    out = _observer(drx=0.05, seed=7).annotate(df.copy())
    assert (out["n_connected_b"] <= out["n_connected"]).all()
    assert abs(out["n_connected_b"].mean() - 95.0) < 0.5
    same = _observer(drx=0.0, seed=7).annotate(df.copy())
    assert (same["n_connected_b"] == same["n_connected"]).all()


def test_aggregate_release_is_not_observed_early():
    rel = np.zeros(200, dtype=int); rel[100] = 30
    df = pd.DataFrame({"n_release": rel, "n_connected": np.zeros(200, dtype=int)})
    out = _observer(delay=1.5, std=0.5, fn=0.05, seed=3).annotate(df)
    inf = out["n_release_inferred"].values
    assert inf[:100].sum() == 0
    assert 0 < inf.sum() <= 30


def test_aggregate_release_fn_and_fp():
    rel = np.full(20000, 2)
    df = pd.DataFrame({"n_release": rel, "n_connected": np.full(20000, 100)})
    none = _observer(delay=0.0, seed=1).annotate(df.copy())
    assert (none["n_release_inferred"] == 2).all()
    fn = _observer(delay=0.0, fn=0.2, seed=1).annotate(df.copy())
    assert abs(fn["n_release_inferred"].mean() - 1.6) < 0.05
    fp = _observer(delay=0.0, fp=0.02, seed=1).annotate(df.copy())
    assert abs(fp["n_release_inferred"].mean() - 4.0) < 0.05


def test_per_ue_releases_are_delayed_and_kept():
    cfg = build_config()
    obs = ModeBObserver(cfg.observation, seed=5)
    truth = {i: [(0, "connect"), (10, "disconnect"), (500, "gt_exit")] for i in range(400)}
    meta = {i: {"is_resident": False, "enter_time": 0, "exit_time": 500} for i in range(400)}
    ev, meta_out = obs.observe_ue_events(truth, meta, total_time=1000)
    disc = [t for evs in ev.values() for (t, et) in evs if et == "disconnect"]
    assert len(disc) == 400
    assert all(t >= 10 for t in disc) and any(t > 10 for t in disc)
    assert meta_out == meta


def test_next_setup_closes_the_preceding_connection():
    truth = {1: [(0, "connect"), (10, "disconnect"), (15, "connect"), (30, "disconnect")]}
    meta = {1: {"enter_time": 0, "exit_time": 100}}
    ev, _ = _observer(delay=10).observe_ue_events(truth, meta, total_time=1000)
    # first release 10 + 10 = 20 is moved to the next setup at 15; second 30 + 10 = 40
    assert ev[1] == [(0, "connect"), (15, "disconnect"), (15, "connect"), (40, "disconnect")]
    ev, _ = _observer(delay=5).observe_ue_events(truth, meta, total_time=1000)
    assert [et for (t, et) in ev[1] if t == 15] == ["disconnect", "connect"]


def test_release_inside_and_outside_the_recorded_interval():
    ev, _ = _observer(delay=3).observe_ue_events(
        {1: [(0, "connect"), (10, "disconnect")]}, {1: {"enter_time": 0, "exit_time": 50}},
        total_time=1000)
    assert (13, "disconnect") in ev[1] and not _ends_connected(ev[1])
    ev, _ = _observer(delay=5).observe_ue_events(
        {1: [(0, "connect"), (4998, "disconnect")]}, {1: {"enter_time": 0, "exit_time": 5000}},
        total_time=5000)
    assert all(et != "disconnect" for (_t, et) in ev[1]) and _ends_connected(ev[1])


def test_observed_histories_alternate_on_a_simulated_trace():
    os.environ.update(LTE_TOTAL_TIME="3000", LTE_WARMUP_SLOTS="600")
    cfg = build_config()
    sim = Sim(seed=7, cfg=cfg.simulation, rrc_timer=10)
    sim.run()
    obs = ModeBObserver(cfg.observation, seed=7)
    ev, _ = obs.observe_ue_events(sim.ue_events, sim.ue_meta,
                                  total_time=cfg.simulation.time.total_slots)
    assert list(ev) == list(sim.ue_events)
    for pid, evs in ev.items():
        setups = [t for t, et in evs if et == "connect"]
        assert setups == [t for t, et in sim.ue_events[pid] if et == "connect"]
        connected = False
        for (_t, et) in sorted(evs, key=event_key):
            if et == "connect":
                assert not connected
                connected = True
            elif et == "disconnect":
                assert connected
                connected = False
