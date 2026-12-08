"""
simulation/engine.py: single-cell LTE control-plane simulator.

The simulator keeps the physical presence and the RRC state of each UE separately and
produces, for every one-second slot, the ground-truth cell occupancy n_present together
with the counts of the control-plane events of that slot. It works at the level of
control-plane events and RRC states. Physical-layer transmission, radio-resource scheduling
and user-plane packets are not reproduced.

Order of processing within a slot:

  1. Arrivals A(t) ~ Poisson(lambda(t)) enter in RRC IDLE; UEs whose departure slot has come
     leave. A connected UE that leaves generates a release without an S1AP UE Context
     Release Request. A Detach Request is generated at departure with a configured
     probability, whatever the RRC state.
  2. Access candidates are collected, at most one entry per UE: service resumption first,
     then, for the other eligible idle UEs, a scheduled background reconnection (UE-initiated
     or through paging), an incoming voice call, and the user-initiated access draw.
  3. All candidates go through one random-access procedure. A UE becomes RRC CONNECTED only
     after successful random access. Its first successful connection generates an Attach
     Request and later ones Service Requests.
  4. Connected UEs: a MeasurementReport is sampled per UE, data activity counts down, and
     when it ends the RRC inactivity timer starts. At timer expiry the eNB releases the
     connection (RRC Connection Release to the UE and S1AP UE Context Release Request to the
     MME) and the UE returns to RRC IDLE.

A warm-up of warmup_slots is simulated before recording. Rows and per-UE events are kept
for t >= 0 only, and recorded t = 0 is midnight.

Random streams: Python's random and the global NumPy stream sample classes, services,
durations and arrivals; self._rng samples the daily scale factors, the arrival bursts and
the idle gaps; the random-access procedure and paging have generators of their own.
"""
from __future__ import annotations

import json
import math
import random
from typing import Optional

import numpy as np
import pandas as pd

from ..config.schema import SimConfig
from .state import State, Person
from .arrival import ArrivalModel, DAY_SLOTS


def _load_idle_gap_pools(path: str):
    """Empirical idle-gap pools of the three background-reconnection classes (seconds)."""
    with open(path) as f:
        raw = json.load(f)["idle_gap"]
    pools = {k: np.asarray(v, dtype=float) for k, v in raw.items() if len(v) > 0}
    print("[EMPIRICAL_BG] loaded idle-gap pools from " + path + ": "
          + ", ".join(f"{k}:n={len(v)}" for k, v in pools.items()))
    return pools


class Sim:
    """Slot-level simulator of a single LTE cell."""

    def __init__(self, seed: int, cfg: SimConfig, rrc_timer: Optional[int] = None):
        random.seed(seed)
        np.random.seed(seed)
        self._rng = np.random.default_rng(seed)
        self._rng_rach = np.random.default_rng((seed << 1) ^ 0x9AC4)
        self._rng_page = np.random.default_rng((seed << 1) ^ 0x7A6E)
        self.seed = seed
        self.cfg = cfg
        rrc_timer_s = float(rrc_timer) if rrc_timer is not None else float(cfg.rrc.inactivity_timer_s)
        self.RRC = cfg.time.seconds_to_slots(rrc_timer_s)
        self.BG = cfg.background.device_bg_class
        self.AF = tuple(cfg.traffic.activity_factor) or tuple([1.0] * 24)
        self.warmup = int(cfg.time.warmup_slots)
        self.horizon = int(cfg.time.total_slots)
        self.total_u = self.warmup + self.horizon
        # Incoming voice calls: per-slot trigger probability of usage class k before h(t)
        # is applied, 3 * eta_k / sum_u h(u).
        self._mt_voice_rate = {
            cls: cfg.paging.mt_voice_per_day * cfg.paging.intensity_factor[cls]
                 / (sum(self.AF) * 3600.0)
            for cls in cfg.paging.intensity_factor
        }
        self.ppl: list[Person] = []
        self.npid = 0
        # per-UE records used for the observation views and the presence labels
        self.ue_events: dict[int, list[tuple[int, str]]] = {}   # pid -> [(t, event)]
        self.ue_meta: dict[int, dict] = {}                      # pid -> classes, arrival, departure
        # UEs whose one-slot connection at the start of recording is not logged
        # (see _open_recording_window)
        self._censor_skip: set[int] = set()

        self._emp_pools = _load_idle_gap_pools(cfg.background.empirical_idle_gap_file)
        # The arrival model draws the daily scale factors and the arrival bursts from
        # self._rng before any idle gap is sampled.
        self.arrival = ArrivalModel(cfg.arrival, self.total_u, self.warmup, self._rng)

        for _ in range(cfg.topology.resident_ues):
            p = self._create_person(0, True); p.state = State.IDLE; self.ppl.append(p)
        for _ in range(cfg.topology.initial_nonresident_ues):
            p = self._create_person(0); p.state = State.IDLE; self.ppl.append(p)

    # ---------- per-UE records ----------
    def _log_event(self, pid, u, et):
        if u >= self.warmup:
            self.ue_events.setdefault(pid, []).append((u - self.warmup, et))

    def _open_record(self, pid, u):
        """Give a paged UE its entry in the per-UE record at the slot of the page if it has
        none yet. The entry holds no event until the UE's first setup or its departure.
        The over-the-air view samples the release-detection delays in the order of this
        record, and every reported run built the record in this order."""
        if u >= self.warmup:
            self.ue_events.setdefault(pid, [])

    def _log_disconnect(self, pid, u):
        if pid in self._censor_skip:
            self._censor_skip.discard(pid)
            return
        self._log_event(pid, u, "disconnect")

    def _record_meta(self, p: Person):
        self.ue_meta[p.pid] = {
            "usage_intensity": p.usage_intensity, "dwell_type": p.dwell_type,
            "device_bg_class": p.device_bg_class, "is_resident": p.is_resident,
            "enter_time": p.enter_time - self.warmup,
            "exit_time": p.exit_time - self.warmup,
        }

    # ---------- sampling ----------
    def _sample_weighted(self, d: dict) -> str:
        r = random.random(); c = 0.0
        for name, cfgd in d.items():
            c += cfgd["weight"]
            if r < c:
                return name
        return list(d.keys())[-1]

    def _sample_service_excluding(self, exclude: tuple, rng) -> str:
        """Service type drawn with the configured weights normalized over the other types."""
        pool = {k: v for k, v in self.cfg.traffic.service_types.items()
                if k not in exclude and v["weight"] > 0}
        tot = sum(v["weight"] for v in pool.values())
        r = rng.random() * tot; c = 0.0
        for name, v in pool.items():
            c += v["weight"]
            if r < c:
                return name
        return list(pool.keys())[-1]

    def _sample_idle_gap(self, bg_class: str) -> int:
        """Idle gap sampled with replacement from the pool of the UE's class, in integer
        slots with a minimum of one."""
        pool = self._emp_pools.get(bg_class)
        if pool is None or not len(pool):
            raise RuntimeError(f"No empirical idle-gap pool for bg_class '{bg_class}'.")
        return max(1, int(self._rng.choice(pool)))

    def _create_person(self, et: int, res: bool = False) -> Person:
        """New UE arriving at slot et, with its three classes and its departure slot."""
        c = self.cfg
        u_cls = self._sample_weighted(c.traffic.usage_intensity)
        dw = self._sample_weighted(c.mobility.dwell_classes)
        bg = self._sample_weighted(self.BG)
        # Two draws from the global NumPy stream whose values are not used. Every reported
        # run made them at this point, and removing them would shift the stream and change
        # all simulated traces, so they stay.
        np.random.beta(2.0, 5.0)
        np.random.normal(0, 3.0)
        mean_dwell = c.mobility.dwell_classes[dw]["mean_dwell"]
        # residence duration of a non-resident UE: max(minimum dwell, floor(Exp(mu_j)))
        ext = (self.total_u + c.mobility.resident_exit_pad_slots) if res \
            else et + max(c.mobility.min_dwell_slots, int(np.random.exponential(mean_dwell)))
        p = Person(
            pid=self.npid, usage_intensity=u_cls, dwell_type=dw, device_bg_class=bg,
            enter_time=et, exit_time=ext, is_resident=res,
            next_bg_reconnect=et + self._sample_idle_gap(bg),
        )
        self._record_meta(p)
        self.npid += 1
        return p

    # ---------- services and connections ----------
    def _start_service(self, p: Person, st: str):
        """Start a new service of type st: sample its total active-traffic duration and,
        for a multi-burst service, the first burst."""
        cfg = self.cfg.traffic.service_types[st]
        td = max(self.cfg.traffic.min_service_duration_slots,
                 int(np.random.normal(cfg["duration_mean"], cfg["duration_std"])))
        p.active_service = st
        p.service_total_remaining = td
        p.in_service_idle = False
        if not cfg.get("multi_rrc", False):
            p.session_remaining = td
            p.service_burst_remaining = td
        else:
            bl_raw = max(1, int(np.random.normal(cfg["burst_len_mean"], cfg["burst_len_std"])))
            bl = min(bl_raw, p.service_total_remaining)
            p.session_remaining = bl
            p.service_burst_remaining = bl

    def _finalize_connect(self, p: Person, u: int, is_bg: bool, via_paging: bool,
                          forced_service: Optional[str]) -> dict:
        """Establish the RRC connection after successful random access and return the
        S1, bearer and NAS event counts it generates."""
        c = self.cfg
        p.state = State.CONNECTED
        if forced_service is not None:                    # incoming voice, or service after a page
            self._start_service(p, forced_service)
        elif p.active_service and p.service_burst_remaining > 0:  # next burst of a service
            p.session_remaining = p.service_burst_remaining
        elif is_bg:                                        # background activity without a service
            bg = self.BG[p.device_bg_class]
            p.session_remaining = max(1, int(np.random.normal(bg["bg_burst_mean"],
                                                              bg["bg_burst_std"])))
            p.active_service = None
        else:                                              # new user-initiated service
            new_service = self._sample_weighted(c.traffic.service_types)
            self._start_service(p, new_service)
        p.in_inactivity_wait = False
        p.inactivity_remaining = 0
        self._log_event(p.pid, u, "connect")

        out = dict(initial_ue_msg=1, ul_nas=0, dl_nas=0, bearer=1, reconfig=1,
                   attach=0, svc_req=0, paging_resp=1 if via_paging else 0)
        if not p.has_attached:
            out["attach"] = 1
            out["ul_nas"] += c.rrc.nas_ul_on_attach
            out["dl_nas"] += c.rrc.nas_dl_on_attach
            p.has_attached = True
        else:
            out["svc_req"] = 1
        return out

    # ---------- random access ----------
    def _rach_procedure(self, n_candidates: int):
        """Random access for all access candidates of one slot.

        Returns (winner flags, counts). Each candidate picks an access opportunity and a
        contention preamble. At attempt i a contention group is detected with probability
        1 - e^-i. A detected group yields one successful access; when several UEs share it,
        one is selected uniformly. Undetected UEs and unsuccessful contenders retry, with at
        most preamble_trans_max attempts in the slot.

        counts: preamble_tx = preamble transmissions including retries, rar = detected
        groups, msg3 = RRC connection request transmissions including colliding ones,
        success = successful accesses.
        """
        rc = self.cfg.rach
        rng = self._rng_rach
        st = dict(preamble_tx=0, rar=0, msg3=0, success=0)
        winners = [False] * n_candidates
        remaining = list(range(n_candidates))
        for attempt in range(1, rc.preamble_trans_max + 1):
            if not remaining:
                break
            st["preamble_tx"] += len(remaining)
            p_det = 1.0 - math.exp(-attempt)
            if len(remaining) == 1:                       # a single candidate cannot collide
                if rng.random() < p_det:
                    i = remaining.pop()
                    st["rar"] += 1; st["msg3"] += 1; st["success"] += 1
                    winners[i] = True
                continue
            raos = rng.integers(0, rc.raos_per_slot, size=len(remaining))
            pres = rng.integers(0, rc.n_preambles, size=len(remaining))
            groups: dict[tuple, list] = {}
            for k, i in enumerate(remaining):
                groups.setdefault((int(raos[k]), int(pres[k])), []).append(i)
            nxt = []
            for key, members in groups.items():
                if rng.random() >= p_det:                 # group not detected
                    nxt.extend(members); continue
                st["rar"] += 1
                if len(members) == 1:
                    st["msg3"] += 1; st["success"] += 1
                    winners[members[0]] = True
                else:                                     # several UEs in one group
                    st["msg3"] += len(members)
                    w = members[int(rng.integers(0, len(members)))]
                    st["success"] += 1; winners[w] = True
                    nxt.extend(m for m in members if m != w)
            remaining = nxt
        return winners, st

    # ---------- one slot ----------
    def step(self, u: int) -> dict:
        c = self.cfg
        n_release = 0; n_release_request = 0
        n_paging_sent = 0; n_paging_response = 0
        n_initial_ue_msg = 0; n_ul_nas = 0; n_dl_nas = 0
        n_bearer_activated = 0; n_rrc_reconfig = 0
        n_attach_request = 0; n_detach_request = 0; n_service_request = 0
        elig = {"low": 0, "medium": 0, "high": 0}   # UEs that reach the user-initiated access draw
        hour = (u % DAY_SLOTS) // 3600
        afac = self.AF[hour]                        # h(t)

        if u > 0 and u % c.gc_interval_slots == 0:
            self.ppl = [p for p in self.ppl if p.state != State.OUT]
        # ---- arrivals ----
        nn = np.random.poisson(self.arrival.intensity(u))
        for _ in range(nn):
            self.ppl.append(self._create_person(u))
        for p in self.ppl:
            if p.state == State.OUT and p.enter_time <= u < p.exit_time:
                p.state = State.IDLE
        # ---- departures ----
        for p in self.ppl:
            if p.state != State.OUT and u >= p.exit_time and not p.is_resident:
                if p.state == State.CONNECTED:
                    n_release += 1                  # release without a release request
                    self._log_disconnect(p.pid, u)
                if random.random() < c.rrc.detach_on_exit_prob:
                    n_detach_request += 1
                    n_ul_nas += 1
                # departure slot, kept in the per-UE record (it is part of the recorded
                # trace hash); the estimators read setups and releases only
                self._log_event(p.pid, u, "gt_exit")
                p.state = State.OUT
                p.session_remaining = 0; p.inactivity_remaining = 0
                p.in_inactivity_wait = False; p.active_service = None
                p.in_service_idle = False

        # ---- access candidates of this slot ----
        # entry: (UE, background access, through paging, service to start, origin)
        # A UE enters the queue at most once per slot. Service resumption comes first, and
        # queued_ids keeps the second loop from adding the same UE again.
        queue: list[tuple] = []
        queued_ids: set[int] = set()

        # (a) service resumption: the service-idle interval has ended
        for p in self.ppl:
            if p.state == State.IDLE and p.in_service_idle:
                p.service_idle_remaining -= 1
                if p.service_idle_remaining <= 0:
                    if p.service_total_remaining > 0:
                        cfgs = c.traffic.service_types[p.active_service]
                        bl = min(max(1, int(np.random.normal(cfgs["burst_len_mean"],
                                                             cfgs["burst_len_std"]))),
                                 p.service_total_remaining)
                        p.service_burst_remaining = bl
                        p.in_service_idle = False
                        queue.append((p, False, False, None, "resume"))
                        queued_ids.add(id(p))
                    else:
                        # No active traffic is left: end the service and schedule the next
                        # background reconnection.
                        p.active_service = None; p.in_service_idle = False
                        p.next_bg_reconnect = u + self._sample_idle_gap(p.device_bg_class)

        # (b) other eligible idle UEs: background reconnection, incoming voice, user access
        ge = random.random() < c.arrival.global_event_prob     # temporary service-demand event
        pg = c.paging
        for p in self.ppl:
            if p.state != State.IDLE or p.in_service_idle or id(p) in queued_ids:
                continue
            ifac = pg.intensity_factor[p.usage_intensity]       # eta_k
            if u >= p.next_bg_reconnect:
                # scheduled background reconnection, through paging with probability 0.05 eta_k
                f_mt = min(0.9, pg.f_mt_base * ifac)
                if self._rng_page.random() < f_mt:
                    k = 1                                        # paging transmissions
                    while k < pg.page_retry_max and self._rng_page.random() >= pg.response_prob:
                        k += 1
                    n_paging_sent += k
                    self._open_record(p.pid, u)
                    answered = (k < pg.page_retry_max) or \
                               (self._rng_page.random() < pg.response_prob)
                    if answered:
                        if self._rng_page.random() < pg.p_engage:
                            # the UE starts a non-voice service on successful access
                            svc = self._sample_service_excluding(("voice",), self._rng_page)
                            queue.append((p, False, True, svc, "bg"))
                        else:
                            queue.append((p, True, True, None, "bg"))
                    else:
                        # no response to any page: the access proceeds as UE-initiated
                        queue.append((p, True, False, None, "bg"))
                else:
                    queue.append((p, True, False, None, "bg"))
                continue
            # incoming voice call: needs an answered page
            if self._rng_page.random() < self._mt_voice_rate[p.usage_intensity] * afac:
                k = 1
                while k < pg.page_retry_max and self._rng_page.random() >= pg.response_prob:
                    k += 1
                n_paging_sent += k
                self._open_record(p.pid, u)
                answered = (k < pg.page_retry_max) or \
                           (self._rng_page.random() < pg.response_prob)
                if answered:
                    queue.append((p, False, True, "voice", "voice"))
                continue
            # user-initiated access: p_k(t) = q_k h(t) g(t) / sum_u h(u)
            elig[p.usage_intensity] += 1
            pa = c.traffic.usage_intensity[p.usage_intensity]["access_prob"] * afac
            if ge:
                pa *= c.arrival.global_event_access_boost
            if random.random() < pa:
                queue.append((p, False, False, None, "user"))

        # ---- random access for all candidates ----
        if queue:
            winners, st = self._rach_procedure(len(queue))
        else:
            winners, st = [], dict(preamble_tx=0, rar=0, msg3=0, success=0)
        n_new_conn = 0
        for idx, (p, is_bg, via_pg, forced, origin) in enumerate(queue):
            if winners[idx]:
                n_new_conn += 1
                r = self._finalize_connect(p, u, is_bg, via_pg, forced)
                n_initial_ue_msg += r["initial_ue_msg"]; n_ul_nas += r["ul_nas"]
                n_dl_nas += r["dl_nas"]; n_bearer_activated += r["bearer"]
                n_rrc_reconfig += r["reconfig"]; n_attach_request += r["attach"]
                n_service_request += r["svc_req"]; n_paging_response += r["paging_resp"]
            else:
                # no successful access within the slot
                if origin == "bg":
                    p.next_bg_reconnect = u + self._sample_idle_gap(p.device_bg_class)
                elif origin == "resume":
                    p.in_service_idle = True; p.service_idle_remaining = 1
                # a failed incoming call or user access is dropped; later slots draw again

        # ---- connected UEs: measurement reports, data activity, inactivity timer ----
        n_meas_report = 0
        for p in self.ppl:
            if p.state == State.CONNECTED:
                if random.random() < c.rrc.meas_report_prob_per_slot:
                    n_meas_report += 1
                if p.in_inactivity_wait:
                    p.inactivity_remaining -= 1
                    if p.inactivity_remaining <= 0:
                        # timer expiry: RRC Connection Release and S1AP UE Context Release
                        # Request; the UE returns to RRC IDLE
                        p.state = State.IDLE
                        p.in_inactivity_wait = False
                        n_release += 1
                        n_release_request += 1
                        self._log_disconnect(p.pid, u)
                        if p.active_service and p.service_total_remaining > 0:
                            cfgs = c.traffic.service_types[p.active_service]
                            if cfgs.get("multi_rrc", False):
                                # wait for a service-idle interval, then resume the service
                                p.service_idle_remaining = max(
                                    1, int(np.random.exponential(cfgs["idle_len_mean"])))
                                p.in_service_idle = True
                            else:
                                p.active_service = None
                        else:
                            p.active_service = None
                        if not p.in_service_idle:
                            # no service left to resume: schedule the next background reconnection
                            p.next_bg_reconnect = u + self._sample_idle_gap(p.device_bg_class)
                else:
                    p.session_remaining -= 1
                    if p.active_service:
                        p.service_total_remaining -= 1
                        p.service_burst_remaining -= 1
                    if p.session_remaining <= 0:
                        p.in_inactivity_wait = True
                        p.inactivity_remaining = self.RRC

        # ---- state counts at the end of the slot ----
        n_connected = 0; n_idle = 0
        cls = {"low": [0, 0], "medium": [0, 0], "high": [0, 0]}
        for p in self.ppl:
            if p.state == State.CONNECTED:
                n_connected += 1; cls[p.usage_intensity][1] += 1
            elif p.state == State.IDLE:
                n_idle += 1; cls[p.usage_intensity][0] += 1
        n_present = n_idle + n_connected

        # n_present, n_idle and the per-usage-class columns are ground truth and no
        # estimator reads them as input. The column set and order are part of the
        # recorded trace hashes.
        return {
            "t": u - self.warmup, "n_present": n_present, "n_connected": n_connected,
            "n_idle": n_idle, "n_new_connections": n_new_conn,
            "n_release": n_release, "n_release_request": n_release_request,
            "n_paging": n_paging_sent,
            "n_initial_ue_msg": n_initial_ue_msg, "n_ul_nas": n_ul_nas,
            "n_dl_nas": n_dl_nas, "n_bearer_activated": n_bearer_activated,
            "n_rrc_request": st["msg3"], "n_rrc_setup": st["success"],
            "n_rrc_setup_complete": st["success"], "n_rrc_reconfig": n_rrc_reconfig,
            "n_meas_report": n_meas_report,
            "n_rach_trigger": st["preamble_tx"], "n_rar": st["rar"],
            "n_rach_success": st["success"],
            "n_attach_request": n_attach_request, "n_detach_request": n_detach_request,
            "n_service_request": n_service_request,
            "n_paging_response": n_paging_response,
            "n_idle_low": cls["low"][0], "n_conn_low": cls["low"][1],
            "n_idle_medium": cls["medium"][0], "n_conn_medium": cls["medium"][1],
            "n_idle_high": cls["high"][0], "n_conn_high": cls["high"][1],
            "n_elig_low": elig["low"], "n_elig_medium": elig["medium"],
            "n_elig_high": elig["high"],
        }

    def _open_recording_window(self):
        """Tracks of UEs that are already connected when recording begins are initialized
        from their connected state: such a UE gets a "connect" event at recorded t = 0.
        This is not a new connection establishment, and no counter is changed.

        A UE whose connection ends within that first slot would get a connect and a
        disconnect at the same t. Its one-slot connection is left out of the per-UE record
        instead: no connect is logged and its next disconnect is skipped."""
        self._censor_skip: set[int] = set()
        for p in self.ppl:
            if p.state == State.CONNECTED:
                releases_now = (p.in_inactivity_wait
                                and p.inactivity_remaining <= 1)
                exits_now = (not p.is_resident
                             and p.exit_time <= self.warmup)
                if releases_now or exits_now:
                    self._censor_skip.add(p.pid)
                else:
                    self._log_event(p.pid, self.warmup, "connect")

    def run(self) -> pd.DataFrame:
        rows = []
        for u in range(self.total_u):
            if u == self.warmup:
                self._open_recording_window()
            row = self.step(u)
            if u >= self.warmup:
                rows.append(row)
        return pd.DataFrame(rows)
