#!/usr/bin/env python3
"""Export the validation database as one zip of CSV files plus manifest.json (see app/validation/export.py).

    uv run --extra app python scripts/export_validation.py [DB] [--out FILE.zip]

DB defaults to <validation_dir>/validation.sqlite; the priority list and practice file are read from the same folder.
Only expert accounts and study hands are exported, by pseudonym; the superadmin and the practice hand stay out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from settings import load_settings
from validation import export
from validation.store import Store

REPO = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    try:
        return subprocess.run(
            ['git', 'rev-parse', '--short=12', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def export_db(db_path: Path, out: Path | None, joints: tuple[str, ...]) -> Path:
    folder = db_path.parent
    priority = folder / 'priority_v1.json'
    practice = folder / 'practice_v1.json'
    doc = json.loads(priority.read_text()) if priority.is_file() else None
    extra = {'exported_by': 'scripts/export_validation.py', 'export_commit': git_commit()}
    if practice.is_file():
        extra['practice_digest'] = json.loads(practice.read_text())['digest']
    store = Store(db_path)
    files = export.build(store, doc, extra, joints, now=time.time())
    manifest = json.loads(files['manifest.json'])
    out = out or folder / export.file_name(time.time(), manifest['simulated'])
    out.write_bytes(export.to_zip(files))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('db', nargs='?', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args(argv)
    s = load_settings()
    path = args.db or s.validation_dir / 'validation.sqlite'
    if not path.is_file():
        print(f'{path} not found', file=sys.stderr)
        return 1
    out = export_db(path, args.out, s.joints)
    print(out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
