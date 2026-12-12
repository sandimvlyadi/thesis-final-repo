"""The hands an expert can open: every hand of the split with its priority tier, plus the practice hand. No Streamlit,
so scripts (the simulated data, the export) use the same rows as the pages."""

from __future__ import annotations

from dataclasses import dataclass

from sim.catalog import PatientEntry


@dataclass(frozen=True)
class HandRow:
    rank: int  # the patient's rank in the priority list
    tier: str
    case: str
    patient: str
    visit: str
    date: str
    side: str


def hand_rows(doc: dict, patients: dict[str, PatientEntry]) -> list[HandRow]:
    """Every hand of the split with its priority tier, in priority order (then date, then side)."""
    tier_of: dict[str, tuple[int, str]] = {}
    for e in doc['entries']:
        for case in e['cases']:
            tier_of[case] = (e['rank'], e['tier'])
    rows = []
    for p in patients.values():
        for v in p.visits.values():
            for side, h in v.hands.items():
                rank, tier = tier_of.get(h.case, (10_000, 'other'))
                rows.append(HandRow(rank, tier, h.case, p.patient, v.visit, v.date, side))
    return sorted(rows, key=lambda r: (r.rank, r.date, r.side))


def practice_row(doc: dict, patients: dict[str, PatientEntry]) -> HandRow:
    """The practice hand as a row of the list (validation split, tier ``practice``)."""
    p = patients[doc['patient']]
    for v in p.visits.values():
        for side, h in v.hands.items():
            if h.case == doc['case']:
                return HandRow(0, 'practice', h.case, p.patient, v.visit, v.date, side)
    raise KeyError(doc['case'])
