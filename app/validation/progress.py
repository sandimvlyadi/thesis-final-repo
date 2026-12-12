"""Progress of every expert for the dashboards: hands finished per tier, the practice hand, and the median active
time per hand and phase (finished study hands only, default idle threshold)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from validation import timing
from validation.store import Store

TIERS = ('P1', 'P2', 'other')


@dataclass
class ExpertProgress:
    user: dict
    profile: dict | None
    practice: str | None  # status of the practice hand
    done: dict[str, int] = field(default_factory=dict)  # tier -> finished hands
    busy: int = 0  # study hands opened and not finished
    active_min: dict[int, float | None] = field(default_factory=dict)  # phase -> median active minutes per hand
    statuses: dict[str, str] = field(default_factory=dict)  # case -> status, study hands only


def expert_progress(store: Store) -> list[ExpertProgress]:
    out = []
    for u in store.users():
        if u['role'] != 'expert':
            continue
        p = ExpertProgress(u, store.profile(u['id']), None, dict.fromkeys(TIERS, 0))
        per_phase: dict[int, list[float]] = {1: [], 2: []}
        for h in store.hands(u['id']):
            if h['tier'] == 'practice':
                p.practice = h['status']
                continue
            p.statuses[h['case_name']] = h['status']
            if h['status'] != 'done':
                p.busy += 1
                continue
            p.done[h['tier']] += 1
            events = store.events(hand_id=h['id'])
            for phase in (1, 2):
                per_phase[phase].append(timing.phase_time(events, h['id'], phase).active / 60)
        p.active_min = {ph: (statistics.median(v) if v else None) for ph, v in per_phase.items()}
        out.append(p)
    return sorted(out, key=lambda e: e.user['pseudonym'] or '')
