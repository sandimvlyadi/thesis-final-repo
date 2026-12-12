"""Active and idle time from the raw event log (protocol: "Pengukuran waktu dan penanganan idle").

Every logged event is an activity signal, except ``hidden`` (the tab was hidden or the browser lost focus). The page
sends a ``heartbeat`` every 15 s only while the tab is visible and the expert moved the mouse, touched, scrolled or
typed in that window.

The time between two consecutive signals of the same hand and phase is a gap. A gap is idle when it is longer than
``threshold`` seconds or starts with ``hidden``; otherwise it is active. Idle gaps are left out whole, not
trimmed to the threshold. All signals are kept, so the analysis can repeat this with 60 and 300 s.

Time spent in the first-use guide is neither active nor idle but counted apart (``guide``): a gap that starts
between ``tour_start`` and ``tour_end``. The guide covers the page, so any answer or opened joint also ends it, in
case ``tour_end`` never arrived (the tab was closed during the guide).

Times are server timestamps (``server_ts``): the browser clock may be off.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

DEFAULT_THRESHOLD = 120.0  # seconds; protocol proposal, sensitivity at 60 and 300
NOT_ACTIVITY = frozenset({'hidden'})
PASSIVE = frozenset({'heartbeat', 'hidden', 'shown', 'tour_start'})  # kinds that do not end the guide
DECISIONS = {1: frozenset({'score'}), 2: frozenset({'review'})}  # kinds that answer for a joint, per phase


@dataclass(frozen=True)
class PhaseTime:
    total: float  # first to last signal
    active: float
    idle: float
    idle_episodes: int
    sessions: int  # distinct browser sessions that sent a signal
    n_signals: int
    guide: float = 0.0  # seconds in the first-use guide, in neither active nor idle


def _sorted(events: Iterable[dict], hand_id: int, phase: int) -> list[dict]:
    rows = [e for e in events if e['hand_id'] == hand_id and e['phase'] == phase]
    return sorted(rows, key=lambda e: (e['server_ts'], e.get('id', 0)))


def _gap_active(first: dict, gap: float, threshold: float) -> bool:
    return first['kind'] not in NOT_ACTIVITY and gap <= threshold


def _in_guide(ev: list[dict]) -> list[bool]:
    """Per event: whether the gap that starts at it falls inside the guide."""
    out, on = [], False
    for e in ev:
        if e['kind'] == 'tour_start':
            on = True
        elif e['kind'] == 'tour_end' or e['kind'] not in PASSIVE:
            on = False
        out.append(on)
    return out


def phase_time(events: Iterable[dict], hand_id: int, phase: int, threshold: float = DEFAULT_THRESHOLD) -> PhaseTime:
    ev = _sorted(events, hand_id, phase)
    if not ev:
        return PhaseTime(0.0, 0.0, 0.0, 0, 0, 0)
    active = idle = guide = 0.0
    episodes = 0
    for (a, b), g in zip(pairwise(ev), _in_guide(ev), strict=False):
        gap = b['server_ts'] - a['server_ts']
        if g:
            guide += gap
        elif _gap_active(a, gap, threshold):
            active += gap
        else:
            idle += gap
            episodes += 1
    sessions = len({e.get('session') for e in ev if e.get('session') is not None})
    total = ev[-1]['server_ts'] - ev[0]['server_ts']
    return PhaseTime(total, active, idle, episodes, sessions, len(ev), guide)


def joint_times(
    events: Iterable[dict], hand_id: int, phase: int, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, float]:
    """Active seconds per joint. A focus episode runs from an event naming a joint (normally ``open_joint``) to the
    next event naming another joint; within it, active gaps count up to the episode's last answer for that joint
    (``score`` in phase 1, ``review`` in phase 2). Looking at a joint without answering adds nothing, so a joint
    opened several times adds the time of each episode that ended in an answer."""
    ev = _sorted(events, hand_id, phase)
    guide = _in_guide(ev)
    out: dict[str, float] = {}
    focus: str | None = None
    pending = 0.0  # active time of the current episode since its last answer
    for i, a in enumerate(ev):
        joint = a.get('joint')
        if joint and joint != focus:
            focus, pending = joint, 0.0
        if focus is not None and joint == focus and a['kind'] in DECISIONS[phase]:
            out[focus] = out.get(focus, 0.0) + pending
            pending = 0.0
        if focus is not None and i + 1 < len(ev):
            gap = ev[i + 1]['server_ts'] - a['server_ts']
            if not guide[i] and _gap_active(a, gap, threshold):
                pending += gap
    return out
