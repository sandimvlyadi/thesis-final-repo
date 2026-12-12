"""Priority list of test-split patients for the expert validation (protocol: "Sampel, target minimum dan urutan
prioritas").

Only dataset labels are used, never the model's outputs, so the list cannot favour cases the model gets right.

- Eligible: patients with exactly one visit that has both hands (left and right) with all joints scored.
- Priority 1 (the shared minimum target): eligible patients whose two hands together hold every grade in
  ``p1_grades`` (0, 1, 2, 3 and 5), in a fixed random order; the first ``n_p1`` of them. The first ``p1_max`` (2)
  candidates are held out of the P2 draw, so changing ``n_p1`` after the timing pilot leaves the P2 order intact; a
  held-out candidate that is not P1 opens Priority 2.
- Priority 2: the remaining eligible patients, split into tertiles of erosion burden (sum of the dataset grades
  over both hands), shuffled within each tertile and interleaved low, middle, high; the first ``n_p2`` of them.
- Other: every other patient of the split (more eligible patients, and patients with several visits or one hand).

The ordering is fully determined by the seed and the labels. ``digest`` hashes the canonical JSON of the list, so a
later change to the file, the seed or the data shows up as a different hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from sim.catalog import PatientEntry

P1_GRADES = (0, 1, 2, 3, 5)
P1_MAX = 2  # protocol: Priority 1 holds 1-2 patients, fixed after the timing pilot
STRATA = ('rendah', 'sedang', 'tinggi')  # erosion-burden tertiles (UI is Indonesian)


@dataclass(frozen=True)
class PriorityEntry:
    rank: int  # 1-based position in the whole list
    tier: str  # 'P1', 'P2' or 'other'
    patient: str
    visit: str | None  # the visit to score (eligible patients); None for 'other'
    cases: tuple[str, ...]  # hand cases of that visit, left first; all hands of the patient for 'other'
    n_hands: int
    burden: int  # sum of dataset grades over ``cases``
    grades: dict[str, int]  # dataset grade -> joint count over ``cases`` (string keys for JSON)
    stratum: str | None  # burden tertile (P2 pool only)
    p1_candidate: bool


def _hands_of(p: PatientEntry):
    return [h for v in p.visits.values() for h in v.hands.values()]


def eligible_visit(p: PatientEntry, n_joints: int) -> str | None:
    """The patient's only visit, if it has both hands with all ``n_joints`` joints; otherwise None."""
    if len(p.visits) != 1:
        return None
    (visit,) = p.visits.values()
    if set(visit.hands) != {'L', 'R'}:
        return None
    if any(len(h.joints) != n_joints for h in visit.hands.values()):
        return None
    return visit.visit


def _grade_counts(hands) -> dict[int, int]:
    out: dict[int, int] = {}
    for h in hands:
        for j in h.joints.values():
            out[j.label] = out.get(j.label, 0) + 1
    return dict(sorted(out.items()))


def tertiles(burdens: list[int]) -> list[str]:
    """Stratum per patient: rank-based thirds (ties broken by input order), so the strata are as equal as possible."""
    n = len(burdens)
    order = sorted(range(n), key=lambda i: (burdens[i], i))
    out = [''] * n
    for pos, i in enumerate(order):
        out[i] = STRATA[min(pos * 3 // n, 2)] if n else ''
    return out


def build_priority(
    patients: dict[str, PatientEntry],
    seed: int,
    n_p1: int,
    n_p2: int,
    n_joints: int = 16,
    p1_grades: tuple[int, ...] = P1_GRADES,
    p1_max: int = P1_MAX,
) -> list[PriorityEntry]:
    rng = np.random.default_rng(seed)
    eligible, other = [], []
    for pid in sorted(patients):
        p = patients[pid]
        visit = eligible_visit(p, n_joints)
        if visit is None:
            other.append(p)
        else:
            eligible.append((p, visit))

    def info(p: PatientEntry, visit: str | None):
        hands = list(p.visits[visit].hands.values()) if visit else _hands_of(p)
        counts = _grade_counts(hands)
        burden = sum(g * c for g, c in counts.items())
        return hands, counts, burden

    cand = [(p, v) for p, v in eligible if set(p1_grades) <= set(info(p, v)[1])]
    cand_ids = {p.patient for p, _ in cand}
    cand = [cand[i] for i in rng.permutation(len(cand))]
    if not 0 <= n_p1 <= p1_max:
        raise ValueError(f'n_p1 must be between 0 and {p1_max}')
    reserved = cand[:p1_max]  # never drawn into P2, so the P2 order does not depend on n_p1
    p1, spare = reserved[:n_p1], reserved[n_p1:]
    reserved_ids = {p.patient for p, _ in reserved}

    pool = [(p, v) for p, v in eligible if p.patient not in reserved_ids]
    strata = tertiles([info(p, v)[2] for p, v in pool])
    buckets = {s: [] for s in STRATA}
    for (p, v), s in zip(pool, strata, strict=True):
        buckets[s].append((p, v, s))
    for s in STRATA:
        buckets[s] = [buckets[s][i] for i in rng.permutation(len(buckets[s]))]
    interleaved = []
    while any(buckets.values()):
        for s in STRATA:
            if buckets[s]:
                interleaved.append(buckets[s].pop(0))

    rows: list[tuple[str, PatientEntry, str | None, str | None]] = [('P1', p, v, None) for p, v in p1]
    p2_order = [(p, v, None) for p, v in spare] + interleaved
    rows += [('P2' if i < n_p2 else 'other', p, v, s) for i, (p, v, s) in enumerate(p2_order)]
    rows += [('other', p, None, None) for p in other]

    out = []
    for rank, (tier, p, visit, stratum) in enumerate(rows, start=1):
        hands, counts, burden = info(p, visit)
        out.append(
            PriorityEntry(
                rank=rank,
                tier=tier,
                patient=p.patient,
                visit=visit,
                cases=tuple(h.case for h in hands),
                n_hands=len(hands),
                burden=burden,
                grades={str(g): c for g, c in counts.items()},
                stratum=stratum,
                p1_candidate=p.patient in cand_ids,
            )
        )
    return out


def to_document(entries: list[PriorityEntry], params: dict) -> dict:
    """The JSON document saved to disk, with ``digest`` = SHA-256 of the canonical JSON of everything else."""
    body = {'params': params, 'entries': [asdict(e) | {'cases': list(e.cases)} for e in entries]}
    return body | {'digest': digest(body)}


def digest(body: dict) -> str:
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(canon.encode()).hexdigest()


def verify(doc: dict) -> bool:
    body = {k: v for k, v in doc.items() if k != 'digest'}
    return doc.get('digest') == digest(body)
