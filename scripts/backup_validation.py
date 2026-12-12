#!/usr/bin/env python3
"""Consistent copy of the validation database, gzipped, with old copies removed.

    uv run --extra app python scripts/backup_validation.py [DB] --out DIR [--keep-days 30]

Uses SQLite's online backup, so the copy is consistent while the app keeps writing (WAL). Writes
DIR/validation_YYYYmmdd_HHMMSS.sqlite.gz and deletes copies in DIR older than --keep-days. Prints the new file.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from settings import load_settings

PATTERN = 'validation_*.sqlite.gz'


def backup(db: Path, out: Path, keep_days: float, now: float | None = None) -> Path:
    now = time.time() if now is None else now
    out.mkdir(parents=True, exist_ok=True)
    target = out / f'validation_{datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S")}.sqlite.gz'
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / 'copy.sqlite'
        src = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        dst = sqlite3.connect(copy)
        try:
            src.backup(dst)
            if dst.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('the copy fails PRAGMA integrity_check')
        finally:
            dst.close()
            src.close()
        partial = target.with_suffix('.part')
        with copy.open('rb') as f, gzip.open(partial, 'wb') as g:
            shutil.copyfileobj(f, g)
        partial.rename(target)
    for old in out.glob(PATTERN):
        if now - old.stat().st_mtime > keep_days * 86400:
            old.unlink()
    return target


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('db', nargs='?', type=Path, default=None)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--keep-days', type=float, default=30)
    args = ap.parse_args(argv)
    db = args.db or load_settings().validation_dir / 'validation.sqlite'
    if not db.is_file():
        print(f'{db} not found', file=sys.stderr)
        return 1
    print(backup(db, args.out, args.keep_days))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
