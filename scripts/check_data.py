#!/usr/bin/env python3
"""Check the RAM-H1200 BE data: joint, patient and class counts per split, and patient leakage between splits.

    uv run python scripts/check_data.py [key=value ...]      # e.g. profile=gpu

Exits with code 1 if anything differs from the expected RAM-H1200 v1 statistics below.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from thesis_final.config import ConfigError, compose
from thesis_final.data.records import load_records
from thesis_final.paths import expand_path

EXPECTED = {  # RAM-H1200 v1, BE scoring, joints with both an image and a score
    'n_joints': {'train': 12688, 'val': 2240, 'test': 4272},
    'n_train_patients': 154,
    'train_class_counts': [10045, 1869, 536, 73, 165],  # grades 0, 1, 2, 3, 5
}


def main(argv: list[str]) -> int:
    try:
        cfg = compose(argv)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    root = expand_path(cfg.profile.data_root)
    joints, classes = list(cfg.data.joints), list(cfg.data.classes)
    print(f'Data: {root}')
    fails: list[str] = []
    patients: dict[str, set[str]] = {}
    summary: dict[str, dict] = {}

    for split in ('train', 'val', 'test'):
        ann_path = root / split / cfg.data.annotation_file
        if not ann_path.is_file():
            fails.append(f'{split}: {ann_path} does not exist')
            continue
        recs = load_records(
            root, split, joints, cfg.data.annotation_file, cfg.data.score_key_prefix, tuple(cfg.data.image_exts)
        )
        ann = json.loads(ann_path.read_text())
        n_scored = sum(1 for v in ann.values() for j in joints if f'{cfg.data.score_key_prefix}{j}' in v)
        n_images = sum(1 for ext in cfg.data.image_exts for _ in (root / split).glob(f'*/*{ext}'))
        bad_grade = sorted({r['score'] for r in recs} - set(classes))
        cc = Counter(r['score'] for r in recs)
        counts = [cc[c] for c in classes]
        patients[split] = {r['patient'] for r in recs}
        summary[split] = {
            'joints': len(recs),
            'patients': len(patients[split]),
            'hands': len({r['case'] for r in recs}),
            'class_counts': counts,
        }
        print(
            f'  {split:5s}: {len(recs):6d} joints, {len(patients[split]):3d} patients, '
            f'{summary[split]["hands"]:4d} hands, classes {dict(zip(classes, counts))}'
        )
        if n_scored != len(recs) or n_images != len(recs):
            print(f'         info: scores {n_scored}, images {n_images}, records (image + score) {len(recs)}')
        if bad_grade:
            fails.append(f'{split}: grades outside {classes}: {bad_grade}')
        if len(recs) != EXPECTED['n_joints'][split]:
            fails.append(f'{split}: {len(recs)} joints != expected {EXPECTED["n_joints"][split]}')

    if 'train' in summary:
        if summary['train']['patients'] != EXPECTED['n_train_patients']:
            fails.append(f'train: {summary["train"]["patients"]} patients != expected {EXPECTED["n_train_patients"]}')
        if summary['train']['class_counts'] != EXPECTED['train_class_counts']:
            fails.append(
                f'train: class counts {summary["train"]["class_counts"]} != expected {EXPECTED["train_class_counts"]}'
            )
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if a in patients and b in patients:
            leak = sorted(patients[a] & patients[b])
            print(f'  patients shared by {a}/{b}: {len(leak)}')
            if leak:
                fails.append(f'patients shared by {a}/{b}: {leak[:5]}')

    if fails:
        print('Data check FAILED:\n  - ' + '\n  - '.join(fails))
        return 1
    print('Data check PASSED: joint counts, training patients and class counts as expected; no patient leakage.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
