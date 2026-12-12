"""The practice hand (protocol: "Pengenalan sebelum mulai"): one hand of the validation split that every expert
scores first, through both phases, to learn the screens. It is never analysed.

Chosen from dataset labels only, with a fixed seed: among hands with all 16 joints whose grades include 0, 1, 2 and
at least one of 3-5, so the practice shows the whole scale. The choice is saved with a digest, like the priority
list, before any expert starts.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict

SPLIT = 'val'
FORMAT = 'practice-v1'


def candidates(records: list[dict], n_joints: int = 16) -> list[str]:
    """Hands (case names) that qualify, sorted."""
    grades: dict[str, list[int]] = defaultdict(list)
    for r in records:
        grades[r['case']].append(int(r['score']))
    out = []
    for case, g in grades.items():
        s = set(g)
        if len(g) == n_joints and {0, 1, 2} <= s and s & {3, 4, 5}:
            out.append(case)
    return sorted(out)


def choose(records: list[dict], seed: int) -> dict:
    pool = candidates(records)
    if not pool:
        raise ValueError('no hand of the split qualifies as the practice hand')
    case = random.Random(seed).choice(pool)
    first = next(r for r in records if r['case'] == case)
    doc = {
        'format': FORMAT,
        'split': SPLIT,
        'seed': seed,
        'n_candidates': len(pool),
        'case': case,
        'patient': first['patient'],
        'date': first['date'],
        'side': first['side'],
    }
    return doc | {'digest': digest(doc)}


def digest(doc: dict) -> str:
    body = {k: v for k, v in doc.items() if k != 'digest'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify(doc: dict) -> bool:
    return doc.get('digest') == digest(doc)
