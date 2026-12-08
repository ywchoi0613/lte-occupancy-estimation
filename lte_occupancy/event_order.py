"""
event_order.py: processing order of per-UE events that share a slot.

In the over-the-air view an observed release that was moved forward to the next setup of
the same UE lands in the slot of that setup:

    t=15  disconnect   (release of the preceding connection)
    t=15  connect      (setup of the next connection)

The release is processed before the setup, which closes the old connection and then opens
the new one. Sorting by the event name would put "connect" first, so every place that
orders events uses the keys below.
"""
from __future__ import annotations

# A lower number is processed first within a slot.
EVENT_PRIORITY = {
    "disconnect": 0,
    "connect": 1,
}
_DEFAULT_PRIORITY = 2   # other events, after setups


def event_priority(event_type: str) -> int:
    return EVENT_PRIORITY.get(event_type, _DEFAULT_PRIORITY)


def event_key(t_et):
    """Sort key of a (t, event) tuple: (slot, priority)."""
    return (t_et[0], event_priority(t_et[1]))


def event_key_with_pid(t_pid_et):
    """Sort key of a (t, pid, event) tuple: (slot, pid, priority). Tracks are independent
    of each other, so the pid only makes the order deterministic."""
    return (t_pid_et[0], t_pid_et[1], event_priority(t_pid_et[2]))
