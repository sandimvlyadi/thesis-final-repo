"""Priority list for the expert validation: eligibility, Priority 1 rule, P2 stability and the digest."""

from __future__ import annotations

from pathlib import Path

import pytest

from sim.catalog import HandEntry, JointEntry, PatientEntry, VisitEntry
from validation.priority import build_priority, tertiles, to_document, verify

JOINTS = [f'J{i}' for i in range(16)]


def _hand(case: str, side: str, grades: list[int]) -> HandEntry:
    h = HandEntry(case, side, Path(f'{case}.bmp'))
    for j, g in zip(JOINTS, grades, strict=True):
        h.joints[j] = JointEntry(j, Path(f'{case}/{j}.bmp'), (0, 0, 1, 1), g)
    return h


def _patient(pid: str, visits: dict[str, dict[str, list[int]]]) -> PatientEntry:
    p = PatientEntry(pid, 'X')
    for date, hands in visits.items():
        v = VisitEntry(f'{pid}_{date}', date)
        for side, grades in hands.items():
            v.hands[side] = _hand(f'{pid}_{date}_{side}', side, grades)
        p.visits[v.visit] = v
    return p


def _grades(*nonzero: int) -> list[int]:
    return list(nonzero) + [0] * (16 - len(nonzero))


@pytest.fixture
def patients() -> dict[str, PatientEntry]:
    out = {}
    for i in range(30):  # plain eligible patients with burden i % 10
        out[f'P{i:02d}'] = _patient(f'P{i:02d}', {'d1': {'L': _grades(*[1] * (i % 10)), 'R': _grades()}})
    for i in range(4):  # P1 candidates: grades 0, 1, 2, 3 and 5 over the two hands
        out[f'C{i}'] = _patient(f'C{i}', {'d1': {'L': _grades(1, 2, 3), 'R': _grades(5, *[1] * i)}})
    out['M0'] = _patient('M0', {'d1': {'L': _grades(1, 2, 3)}, 'd2': {'R': _grades(5)}})  # two visits: not eligible
    out['S0'] = _patient('S0', {'d1': {'L': _grades(1, 2, 3, 5)}})  # one hand: not eligible
    return out


def test_tiers_and_ranks(patients):
    entries = build_priority(patients, seed=7, n_p1=1, n_p2=10, n_joints=16)
    assert [e.rank for e in entries] == list(range(1, len(entries) + 1))
    assert {e.patient for e in entries} == set(patients)
    assert [e.tier for e in entries[:11]] == ['P1'] + ['P2'] * 10
    p1 = entries[0]
    assert p1.patient.startswith('C') and p1.p1_candidate and p1.n_hands == 2
    assert {e.patient for e in entries if e.p1_candidate} == {'C0', 'C1', 'C2', 'C3'}  # not M0, not S0
    assert {e.patient for e in entries if e.visit is None} == {'M0', 'S0'}
    assert all(e.tier == 'other' for e in entries if e.patient in ('M0', 'S0'))


def test_p2_order_does_not_depend_on_n_p1(patients):
    one = build_priority(patients, seed=7, n_p1=1, n_p2=10, n_joints=16)
    two = build_priority(patients, seed=7, n_p1=2, n_p2=10, n_joints=16)
    assert [e.patient for e in one] == [e.patient for e in two]
    assert one[1].tier == 'P2' and two[1].tier == 'P1' and one[1].p1_candidate
    assert sum(e.tier == 'P2' for e in one) == sum(e.tier == 'P2' for e in two) == 10


def test_deterministic_and_seed_dependent(patients):
    a = build_priority(patients, seed=7, n_p1=1, n_p2=10, n_joints=16)
    b = build_priority(patients, seed=7, n_p1=1, n_p2=10, n_joints=16)
    c = build_priority(patients, seed=8, n_p1=1, n_p2=10, n_joints=16)
    assert a == b
    assert [e.patient for e in a] != [e.patient for e in c]


def test_p2_interleaves_strata(patients):
    entries = build_priority(patients, seed=7, n_p1=2, n_p2=9, n_joints=16)
    strata = [e.stratum for e in entries if e.tier == 'P2']
    assert strata == ['rendah', 'sedang', 'tinggi'] * 3


def test_n_p1_bounds(patients):
    with pytest.raises(ValueError):
        build_priority(patients, seed=7, n_p1=3, n_p2=10, n_joints=16)


def test_tertiles_are_balanced():
    assert tertiles([5, 1, 3, 2, 4, 6]) == ['tinggi', 'rendah', 'sedang', 'rendah', 'sedang', 'tinggi']
    assert tertiles([]) == []


def test_digest_detects_changes(patients):
    doc = to_document(build_priority(patients, seed=7, n_p1=1, n_p2=10, n_joints=16), {'seed': 7})
    assert verify(doc)
    doc['entries'][0]['tier'] = 'P2'
    assert not verify(doc)
