"""simulation/state.py: per-UE state of the simulator."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional


class State(IntEnum):
    OUT = 0          # outside the cell
    IDLE = 1         # present in the cell, RRC IDLE
    CONNECTED = 2    # present in the cell, RRC CONNECTED


@dataclass
class Person:
    """One UE. Each modeled person carries one UE.

    The three classes are assigned at arrival and stay fixed. All times are slots.
    """
    pid: int
    usage_intensity: str                  # usage class: low | medium | high
    dwell_type: str                       # dwell class: transient | regular | stationary
    device_bg_class: str                  # background-reconnection class: chatty | moderate | quiet_bg
    enter_time: int                       # arrival slot
    exit_time: int                        # departure slot (present while enter_time <= t < exit_time)
    state: State = State.OUT
    is_resident: bool = False
    has_attached: bool = False            # False until the first successful connection
    session_remaining: int = 0            # data activity left in the current connection
    in_inactivity_wait: bool = False      # the RRC inactivity timer is running
    inactivity_remaining: int = 0
    next_bg_reconnect: int = 0            # slot of the next scheduled background reconnection
    active_service: Optional[str] = None  # service in progress, if any
    service_total_remaining: int = 0      # active-traffic duration left in that service
    service_burst_remaining: int = 0      # traffic left in the current burst
    in_service_idle: bool = False         # waiting in RRC IDLE for the next burst
    service_idle_remaining: int = 0
