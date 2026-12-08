"""Simulator tests: trace hashes, arrival profiles, event-count relations, access queue."""
from __future__ import annotations

import collections
import hashlib
import json
import os
from dataclasses import replace

import numpy as np
import pytest

from lte_occupancy.config.defaults import build_config, SCALE_PROFILES
from lte_occupancy.simulation.engine import Sim
from lte_occupancy.simulation import arrival_profiles as ap
from lte_occupancy.event_order import event_key

DAY = 86_400

# Hashes of a short trace: seed 7, default setting, RRC inactivity timer 10 s, 600 warm-up
# slots and 2,000 recorded slots.
GOLDEN = {"dataframe": "41f6d3b847877a73",
          "ue_events": "1ad6d3a6f3294e05",
          "ue_meta": "efcb09105af3f3d6"}

SHORT = dict(LTE_TOTAL_TIME="7200", LTE_WARMUP_SLOTS="600", LTE_SCALE_PROFILE="small")


def _canonical(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _config(**env):
    os.environ.update({k: str(v) for k, v in env.items()})
    return build_config()


def _run(seed=7, **env):
    cfg = _config(**{**SHORT, **env})
    sim = Sim(seed, cfg.simulation)
    return sim, sim.run()


def test_trace_hashes():
    """The simulated counts, the per-UE records and the per-UE metadata of a fixed seed
    and configuration do not change."""
    cfg = _config(LTE_TOTAL_TIME=2000, LTE_WARMUP_SLOTS=600, LTE_ARRIVAL_PROFILE="comprehensive",
                  LTE_SCALE_PROFILE="large", LTE_SERVICE_MIX="balanced")
    sim = Sim(seed=7, cfg=cfg.simulation, rrc_timer=10)
    df = sim.run()
    got = {"dataframe": hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16],
           "ue_events": _canonical(sim.ue_events),
           "ue_meta": _canonical(sim.ue_meta)}
    assert got == GOLDEN


def test_arrival_profiles_meet_targets():
    """Every profile has daily mean one, its principal peaks within 18 min of the stated
    times and a peak-to-valley ratio within a factor of 1.5 of its target."""
    for r in ap.all_reports():
        assert abs(r["mean"] - 1.0) < 1e-9, r
        for a, t in zip(r["peaks_h_achieved"], r["peaks_h_target"]):
            assert abs(a - t) <= 0.30, r
        assert 1 / 1.5 <= r["pv_achieved"] / r["pv_target"] <= 1.5, r


def test_default_population_and_horizon():
    cfg = _config(LTE_TOTAL_DAYS=5, LTE_WARMUP_DAYS=1)
    t = cfg.simulation.time
    assert t.total_slots == 5 * DAY and t.warmup_slots == DAY
    assert cfg.simulation.arrival.diurnal_period_slots == DAY
    assert cfg.simulation.topology.resident_ues == 30
    assert cfg.simulation.topology.initial_nonresident_ues == 290
    assert cfg.simulation.arrival.base_rate == pytest.approx(0.06444, abs=5e-6)


def test_cell_scales_follow_population_equation():
    """lambda_0 = (N_target - N_resident) / sum_j pi_j mu_j with sum_j pi_j mu_j = 4,500 s."""
    for scale, sp in SCALE_PROFILES.items():
        cfg = _config(LTE_SCALE_PROFILE=scale)
        topo = cfg.simulation.topology
        assert topo.resident_ues == sp["n_res"]
        assert topo.initial_nonresident_ues == sp["n_target"] - sp["n_res"]
        assert cfg.simulation.arrival.base_rate == pytest.approx(
            (sp["n_target"] - sp["n_res"]) / 4500.0)


def test_access_probability_from_session_rates():
    """Per-slot access probability before h(t) and g(t): q_k / sum_u h(u), with the
    denominator 58,680."""
    cfg = _config()
    ui = cfg.simulation.traffic.usage_intensity
    act = sum(cfg.simulation.traffic.activity_factor) * 3600.0
    assert act == pytest.approx(58_680.0)
    for cls, q in (("low", 15.0), ("medium", 55.0), ("high", 150.0)):
        assert ui[cls]["sessions_per_day_target"] == q
        assert ui[cls]["access_prob"] == pytest.approx(q / act)


def test_unknown_names_raise():
    for var, bad in [("LTE_SCALE_PROFILE", "huge"), ("LTE_SERVICE_MIX", "typo"),
                     ("LTE_BG_MIX", "typo")]:
        os.environ[var] = bad
        with pytest.raises(ValueError):
            build_config()
        del os.environ[var]


def test_event_count_relations():
    """Relations between the event counts of a slot (Supplemental Information, Cell-level
    aggregate inputs)."""
    sim, df = _run()
    assert len(df) == int(SHORT["LTE_TOTAL_TIME"])
    assert df["t"].iloc[0] == 0 and df["t"].iloc[-1] == len(df) - 1
    assert df["n_present"].min() > 0
    assert (df["n_present"] == df["n_connected"] + df["n_idle"]).all()
    # the connection-establishment counters have the same values
    for col in ("n_rrc_setup", "n_rrc_setup_complete", "n_rach_success",
                "n_initial_ue_msg", "n_bearer_activated", "n_rrc_reconfig"):
        assert (df[col] == df["n_new_connections"]).all(), col
    assert (df["n_rach_trigger"] >= df["n_rar"]).all()
    assert (df["n_rrc_request"] >= df["n_rrc_setup"]).all()
    assert (df["n_new_connections"] == df["n_attach_request"] + df["n_service_request"]).all()
    assert (df["n_ul_nas"] == 5 * df["n_attach_request"] + df["n_detach_request"]).all()
    assert (df["n_dl_nas"] == 6 * df["n_attach_request"]).all()
    # a release at physical departure has no release request
    assert (df["n_release"] >= df["n_release_request"]).all()
    assert int((df["n_release"] - df["n_release_request"]).sum()) > 0
    assert (df["n_paging"] >= df["n_paging_response"]).all()


def test_random_access_under_load():
    """300 simultaneous candidates: every preamble transmission is counted, a detected
    group yields one success, and several UEs in one group appear as more RRC connection
    requests than successes."""
    cfg = _config(**SHORT)
    sim = Sim(1, cfg.simulation)
    msg3 = success = 0
    for _ in range(10):
        winners, st = sim._rach_procedure(300)
        assert st["preamble_tx"] >= 300
        assert st["rar"] <= st["preamble_tx"]
        assert st["msg3"] >= st["success"]
        assert sum(winners) == st["success"] == st["rar"]
        msg3 += st["msg3"]; success += st["success"]
    assert msg3 > success


def test_paging_selection_leaves_trace_unchanged_without_service():
    """Paging has its own random generator. With no service after an answered page and no
    incoming voice, the paging selection probability changes the paging counts and leaves
    occupancy and connection establishments unchanged."""
    base = _config(**SHORT)

    def with_paging(f_mt):
        pg = replace(base.simulation.paging, f_mt_base=f_mt, p_engage=0.0, mt_voice_per_day=0.0)
        return replace(base.simulation, paging=pg)

    d0 = Sim(11, with_paging(0.0)).run()
    d1 = Sim(11, with_paging(0.6)).run()
    assert (d0["n_present"].to_numpy() == d1["n_present"].to_numpy()).all()
    assert (d0["n_new_connections"].to_numpy() == d1["n_new_connections"].to_numpy()).all()
    assert int(d0["n_paging"].sum()) == 0 and int(d1["n_paging"].sum()) > 0
    assert int(d1["n_paging_response"].sum()) > 0


def test_one_queue_entry_per_ue_per_slot():
    """A UE becomes connected at most once per slot, and its recorded setups and releases
    alternate."""
    from lte_occupancy.simulation import engine as E

    cfg = _config(**SHORT)
    calls = collections.Counter()
    orig = E.Sim._finalize_connect

    def counting(self, p, u, *a, **k):
        calls[(p.pid, u)] += 1
        return orig(self, p, u, *a, **k)

    E.Sim._finalize_connect = counting
    try:
        sim = E.Sim(seed=7, cfg=cfg.simulation)
        sim.run()
    finally:
        E.Sim._finalize_connect = orig
    assert not {k: v for k, v in calls.items() if v > 1}

    kinds = {et for evs in sim.ue_events.values() for _, et in evs}
    assert kinds == {"connect", "disconnect", "gt_exit"}
    for evs in sim.ue_events.values():
        connected = False
        for _t, et in sorted(evs, key=event_key):
            if et == "connect":
                assert not connected
                connected = True
            elif et == "disconnect":
                assert connected
                connected = False


def test_presence_matches_metadata():
    """n_present equals the number of UEs whose arrival and departure slots enclose t."""
    sim, df = _run(seed=3)
    T = len(df)
    count = np.zeros(T + 1, dtype=int)
    for m in sim.ue_meta.values():
        lo, hi = max(m["enter_time"], 0), min(m["exit_time"], T)
        if lo < hi:
            count[lo] += 1; count[hi] -= 1
    assert (np.cumsum(count)[:T] == df["n_present"].to_numpy()).all()
