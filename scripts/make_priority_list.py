#!/usr/bin/env python3
"""Build the expert-validation priority list from the test-split labels (see app/validation/priority.py).

    uv run --extra app python scripts/make_priority_list.py [--out PATH] [--seed N] [--n-p1 N] [--n-p2 N] [--force]
    uv run --extra app python scripts/make_priority_list.py --show PATH     # print a saved list and check its hash

The file is meant to be written once, before the first expert starts, and never changed: an existing file is
only replaced with --force. Its ``digest`` is recorded with every expert answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from settings import load_settings
from sim.catalog import load_split
from validation.priority import P1_GRADES, build_priority, to_document, verify

DEFAULT_SEED = 20261212  # fixed on 2026-12-12, before any expert saw a case; do not change
SPLIT = 'test'


def show(doc: dict) -> None:
    p = doc['params']
    ok = 'OK' if verify(doc) else 'MISMATCH'
    print(f'seed {p["seed"]} | P1 {p["n_p1"]} | P2 {p["n_p2"]} | digest {doc["digest"][:16]} ({ok})')
    for e in doc['entries']:
        if e['tier'] == 'other' and not e['p1_candidate']:
            continue
        grades = ' '.join(f'{g}:{c}' for g, c in e['grades'].items())
        flag = ' (kandidat P1)' if e['p1_candidate'] and e['tier'] != 'P1' else ''
        print(
            f'{e["rank"]:>3} {e["tier"]:<5} {e["patient"]:<12} {e["visit"] or "-":<32} '
            f'beban {e["burden"]:>3} {e["stratum"] or "-":<7} grade {grades}{flag}'
        )
    tiers = {t: sum(e['tier'] == t for e in doc['entries']) for t in ('P1', 'P2', 'other')}
    hands = {t: sum(e['n_hands'] for e in doc['entries'] if e['tier'] == t) for t in tiers}
    print(f'pasien per tingkat {tiers} | tangan per tingkat {hands}')


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=None, help='default: <validation_dir>/priority_v1.json')
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED)
    ap.add_argument('--n-p1', type=int, default=1)
    ap.add_argument('--n-p2', type=int, default=10)
    ap.add_argument('--force', action='store_true', help='replace an existing file')
    ap.add_argument('--show', type=Path, default=None, help='print a saved list and exit')
    args = ap.parse_args(argv)

    if args.show:
        show(json.loads(args.show.read_text()))
        return 0

    s = load_settings()
    out = args.out or s.validation_dir / 'priority_v1.json'
    if out.exists() and not args.force:
        print(f'{out} exists; it is locked once experts start. Use --force to replace it.', file=sys.stderr)
        return 1
    patients = load_split(s.be_root, SPLIT, list(s.joints))
    entries = build_priority(patients, args.seed, args.n_p1, args.n_p2, n_joints=len(s.joints))
    ann = s.be_root / SPLIT / '_annotation_be_scores.json'
    params = {
        'split': SPLIT,
        'seed': args.seed,
        'n_p1': args.n_p1,
        'n_p2': args.n_p2,
        'p1_grades': list(P1_GRADES),
        'eligible': 'one visit with both hands, all joints scored',
        'p2_strata': 'burden tertiles, interleaved low-middle-high',
        'annotation_sha256': hashlib.sha256(ann.read_bytes()).hexdigest(),
    }
    doc = to_document(entries, params)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n')
    show(doc)
    print(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
