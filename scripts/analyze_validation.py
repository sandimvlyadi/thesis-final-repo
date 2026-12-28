#!/usr/bin/env python3
"""Analyse an export of the expert validation (see app/validation/analysis.py) and write the report.

    uv run --extra app python scripts/analyze_validation.py EXPORT(.zip or unpacked folder) [--out DIR]
        [--margin 0.10] [--n-boot 2000] [--seed 20261212]

Dataset labels of the test split are read from the dataset and joined here; the export never holds them. Writes
laporan.md (Indonesian), hasil.json, konsensus.csv, per_ahli.csv and per_sendi.csv to DIR (default: next to the
export, named after the zip without .zip, or after the folder with _analisis).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from settings import load_settings
from thesis_final.data.records import load_records
from validation import analysis, export, report

SPLIT = 'test'


def test_labels() -> dict[tuple[str, str], int]:
    s = load_settings()
    return {(r['case'], r['joint']): int(r['score']) for r in load_records(s.be_root, SPLIT, list(s.joints))}


def analyze_zip(path: Path, out: Path, labels: dict, margin: float, n_boot: int, seed: int) -> dict:
    data = analysis.load(export.read_zip(path), labels)
    res = analysis.analyze(data, n_boot=n_boot, seed=seed, margin=margin)
    report.write(res, out)
    return res


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('export', type=Path)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--margin', type=float, default=analysis.MARGIN)
    ap.add_argument('--n-boot', type=int, default=analysis.N_BOOT)
    ap.add_argument('--seed', type=int, default=analysis.SEED)
    args = ap.parse_args(argv)
    default = (
        args.export.with_name(args.export.name + '_analisis') if args.export.is_dir() else args.export.with_suffix('')
    )
    out = args.out or default
    analyze_zip(args.export, out, test_labels(), args.margin, args.n_boot, args.seed)
    print(out / 'laporan.md')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
