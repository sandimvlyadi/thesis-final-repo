#!/usr/bin/env python3
"""Choose and save the practice hand of the expert validation (see app/validation/practice.py).

    uv run --extra app python scripts/make_practice_hand.py [--seed 20261212] [--out PATH] [--force]

Then build its model outputs (validation split, this hand only):

    uv run --extra app python scripts/make_model_outputs.py --split val --case CASE --out <dir>/model_..._practice.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from settings import load_settings
from thesis_final.data.records import load_records
from validation import practice

DEFAULT_SEED = 20261212


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)
    s = load_settings()
    out = args.out or s.validation_dir / 'practice_v1.json'
    if out.exists() and not args.force:
        print(f'{out} exists. Use --force to replace it.', file=sys.stderr)
        return 1
    doc = practice.choose(load_records(s.be_root, practice.SPLIT, list(s.joints)), args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + '\n')
    print(f'practice hand {doc["case"]} (1 of {doc["n_candidates"]} candidates), digest {doc["digest"][:16]}')
    print(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
