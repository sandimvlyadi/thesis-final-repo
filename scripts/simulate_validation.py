#!/usr/bin/env python3
"""Simulated validation data in four scenarios, each exported and analysed, plus one comparison table.

    uv run --extra app python scripts/simulate_validation.py [--out DIR] [--scenario NAME ...] [--seed 20261212]
        [--n-boot 2000] [--margin 0.10] [--force]

Scenarios (app/validation/simulate.py): penuh (all of P1 and P2), hanya_p1, hanya_p2, campuran (random). For each,
DIR/<scenario>/ gets its own validation.sqlite, links to the study files (so the app can open it with
THESIS_APP_VALIDATION_DIR=DIR/<scenario>), ekspor.zip and analisis/laporan.md. DIR/perbandingan.md compares them.

DIR defaults to <runs_root>/validation-sim and can never be the real validation folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from settings import load_settings
from sim.catalog import load_split
from validation import analysis, export, report, simulate, web
from validation.hands import hand_rows, practice_row
from validation.model_outputs import ModelOutputs
from validation.store import Store

NOTES = {
    'penuh': 'semua ahli menuntaskan Prioritas 1 dan 2.',
    'hanya_p1': 'semua ahli hanya menuntaskan Prioritas 1 (target minimum).',
    'hanya_p2': 'semua ahli menuntaskan Prioritas 2, tidak ada yang membuka Prioritas 1.',
    'campuran': 'acak: dua ahli menuntaskan Prioritas 1, satu berhenti di tengah, satu melewatkannya; sebagian '
    'Prioritas 2 dan tangan lain; beberapa tangan belum selesai; satu ahli hanya mengerjakan tangan latihan.',
}


def labels_of(patients) -> dict[tuple[str, str], int]:
    return {
        (h.case, j.joint): j.label
        for p in patients.values()
        for v in p.visits.values()
        for h in v.hands.values()
        for j in h.joints.values()
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--scenario', action='append', choices=simulate.SCENARIOS, default=None)
    ap.add_argument('--seed', type=int, default=analysis.SEED)
    ap.add_argument('--n-boot', type=int, default=analysis.N_BOOT)
    ap.add_argument('--margin', type=float, default=analysis.MARGIN)
    ap.add_argument('--force', action='store_true', help='replace the databases of earlier runs')
    args = ap.parse_args(argv)

    s = load_settings()
    files = web.files(s)
    if not files.ready:
        print(f'study files missing in {s.validation_dir}', file=sys.stderr)
        return 1
    out = (args.out or s.runs_root / 'validation-sim').resolve()
    if out == s.validation_dir.resolve() or (out / 'validation.sqlite').resolve() == files.db.resolve():
        print('the output folder is the real validation folder; choose another', file=sys.stderr)
        return 1

    doc = json.loads(files.priority.read_text())
    pdoc = json.loads(files.practice.read_text())
    test = load_split(s.be_root, web.SPLIT, list(s.joints))
    val = load_split(s.be_root, 'val', list(s.joints))
    rows = hand_rows(doc, test)
    practice = practice_row(pdoc, val)
    mo, pmo = ModelOutputs.load(files.model), ModelOutputs.load(files.practice_model)

    def snapshot(case: str, joint: str):
        return (pmo if case == practice.case else mo).snapshot(case, joint)

    labels, practice_labels = labels_of(test), labels_of(val)
    results = {}
    for name in args.scenario or simulate.SCENARIOS:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        db_path = d / 'validation.sqlite'
        if db_path.exists():
            if not args.force:
                print(f'{db_path} exists; use --force to replace it', file=sys.stderr)
                return 1
            for f in d.glob('validation.sqlite*'):
                f.unlink()
        for f in (files.priority, files.model, files.practice, files.practice_model):
            link = d / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
        clock = simulate.Clock(simulate.START)
        store = Store(db_path, clock=clock)
        simulate.run(
            store, clock, name, rows, practice, s.joints, labels, practice_labels, snapshot, mo.meta, doc['digest'],
            args.seed,
        )  # fmt: skip
        extra = {'exported_by': 'scripts/simulate_validation.py', 'scenario': name, 'seed': args.seed}
        zf = export.build(store, doc, extra, s.joints, now=clock.t)
        (d / 'ekspor.zip').write_bytes(export.to_zip(zf))
        data = analysis.load(export.read_zip(d / 'ekspor.zip'), labels)
        res = analysis.analyze(data, n_boot=args.n_boot, seed=args.seed, margin=args.margin)
        report.write(res, d / 'analisis', title=f'Laporan analisis validasi ahli: simulasi “{name}”')
        results[name] = res
        p = res['primary']
        print(f'{name}: {res["hands"]} | primary {p["status"]} | {d / "analisis" / "laporan.md"}')
    (out / 'perbandingan.md').write_text(report.compare_md(results, {n: NOTES[n] for n in results}), encoding='utf-8')
    print(out / 'perbandingan.md')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
