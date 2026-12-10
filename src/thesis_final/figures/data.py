"""Read what a run folder holds for the figures: results.json, predictions per seed, training history and logits.

A folder made by ``evaluate --logits-dir`` holds no history or logits of its own; they are looked up in the
folder recorded as ``results.json -> source_logits.dir``.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class RunData:
    run_dir: Path
    results: dict[str, Any]
    classes: list[int]
    seeds: list[str]  # 's42', ...
    preds: dict[str, list[dict[str, Any]]]
    source_dir: Path | None
    ece_bins: int = 15
    n_boot: int = 0

    @property
    def alpha(self) -> float:
        return float(self.results['calibrate']['alpha'])

    @property
    def groups(self) -> list[list[int]] | None:
        c = self.results['calibrate']
        return c.get('groups') if c.get('grouping') == 'dgcp' else None

    def seed_file(self, seed: str, name: str) -> Path | None:
        for base in (self.run_dir, self.source_dir):
            if base is not None and (base / seed / name).is_file():
                return base / seed / name
        return None

    def same_joints(self) -> bool:
        """Whether every seed predicts the same test joints in the same order (needed for pooled statistics)."""
        ref = [(r['case'], r['joint']) for r in self.preds[self.seeds[0]]]
        return all([(r['case'], r['joint']) for r in self.preds[s]] == ref for s in self.seeds[1:])


_INT = ('pred_grade', 'set_lo', 'set_hi', 'set_size', 'true_grade')


def read_predictions(path: Path) -> tuple[list[dict[str, Any]], list[int]]:
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        classes = [int(c[2:]) for c in reader.fieldnames or [] if c.startswith('p_')]
        rows = []
        for r in reader:
            row: dict[str, Any] = dict(r)
            for k in _INT:
                row[k] = int(r[k])
            for g in classes:
                row[f'p_{g}'] = float(r[f'p_{g}'])
            rows.append(row)
    return rows, classes


def _source_dir(run_dir: Path, recorded: str | None) -> Path | None:
    if not recorded:
        return None
    p = Path(recorded)
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, run_dir.parent.parent / p, run_dir.parent / p.name]
    return next((c for c in candidates if c.is_dir()), None)


def load_run(run_dir: Path) -> RunData:
    results = json.loads((run_dir / 'results.json').read_text())
    seeds = [f's{s}' for s in results['seeds']]
    preds: dict[str, list[dict[str, Any]]] = {}
    classes: list[int] = []
    for s in seeds:
        preds[s], classes = read_predictions(run_dir / s / 'predictions.csv')
    ece_bins, n_boot = 15, 0
    cfg_path = run_dir / 'config.yaml'
    if cfg_path.is_file():
        import yaml

        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        ev = cfg.get('evaluate', {}) or {}
        ece_bins, n_boot = int(ev.get('ece_bins', ece_bins)), int(ev.get('n_boot', 0) or 0)
    return RunData(
        run_dir=run_dir,
        results=results,
        classes=classes,
        seeds=seeds,
        preds=preds,
        source_dir=_source_dir(run_dir, results.get('source_logits', {}).get('dir')),
        ece_bins=ece_bins,
        n_boot=n_boot,
    )


def read_history(path: Path) -> dict[str, list[float]]:
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]} if rows else {}


def read_test_logits(path: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]]:
    with np.load(path, allow_pickle=False) as z:
        keys = list(zip(z['case'].tolist(), z['joint'].tolist()))
        return np.asarray(z['logits'], dtype=np.float64), np.asarray(z['labels'], dtype=np.int64), keys
