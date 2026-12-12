#!/usr/bin/env python3
"""Active and idle time of every hand in a validation database, per phase, plus the median active time per joint.

    uv run --extra app python scripts/validation_timing.py [DB] [--threshold 120] [--threshold 60 ...]

DB defaults to <validation_dir>/validation.sqlite. Times are in seconds; see app/validation/timing.py for the rules.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from settings import load_settings
from validation import timing
from validation.store import Store


def report(db: Store, threshold: float) -> None:
    print(f'\nidle threshold {threshold:g} s')
    head = ('user', 'hand', 'status', 'ph', 'total', 'active', 'idle', 'guide', 'ep', 'ses')
    print('{:<14} {:<34} {:<7} {:>2} {:>7} {:>7} {:>7} {:>6} {:>3} {:>3}'.format(*head))
    per_joint: dict[int, list[float]] = {1: [], 2: []}
    for u in db.users():
        for h in db.hands(u['id']):
            events = db.events(hand_id=h['id'])
            for phase in (1, 2):
                t = timing.phase_time(events, h['id'], phase, threshold)
                if not t.n_signals:
                    continue
                print(
                    f'{u["username"]:<14} {h["case_name"]:<34} {h["status"]:<7} {phase:>2} {t.total:>7.0f} '
                    f'{t.active:>7.0f} {t.idle:>7.0f} {t.guide:>6.0f} {t.idle_episodes:>3} {t.sessions:>3}'
                )
                per_joint[phase] += list(timing.joint_times(events, h['id'], phase, threshold).values())
    for phase, values in per_joint.items():
        if values:
            med = statistics.median(values)
            print(f'phase {phase}: {len(values)} joints answered, median active time per joint {med:.0f} s')


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('db', nargs='?', type=Path, default=None)
    ap.add_argument('--threshold', type=float, action='append', default=None)
    args = ap.parse_args(argv)
    path = args.db or load_settings().validation_dir / 'validation.sqlite'
    if not path.is_file():
        print(f'{path} not found', file=sys.stderr)
        return 1
    db = Store(path)
    for th in args.threshold or [timing.DEFAULT_THRESHOLD]:
        report(db, th)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
