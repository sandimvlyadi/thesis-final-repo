"""Steps 9-12: the official numbers recomputed from stored logits must equal the run's predictions.csv."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from sim.catalog import discover_runs
from sim.official import Calibration, find, load_calibration, load_logits, official

CLASSES = [0, 1, 2, 3, 5]
RUNS = Path(__file__).resolve().parents[2] / 'runs'


def _cal(**kw) -> Calibration:
    base = {
        'T': 1.5,
        'alpha': 0.1,
        'grouping': 'dgcp',
        'groups': [[0], [1], [2, 3, 4]],
        'q': [0.9, 0.95, 0.99, 0.99, 0.99],
        'q_source': ['class', 'class', 'group', 'group', 'group'],
        'n_cal': [100, 100, 5, 3, 2],
        'tol': 1e-9,
        't_grid': [1.0, 1.5],
        'n_tune': 10,
        'min_class_n': 100,
    }
    return Calibration(**(base | kw))


def test_temperature_and_aps_by_hand():
    z = np.array([2.0, 1.0, 0.5, -1.0, -2.0])
    o = official(z, _cal())
    e = np.exp(z / 1.5)
    np.testing.assert_allclose(o.p, e / e.sum(), atol=1e-12)
    order = np.argsort(-np.asarray(o.p))
    cum = np.cumsum(np.asarray(o.p)[order])
    np.testing.assert_allclose(np.asarray(o.scores)[order], cum, atol=1e-12)
    assert o.top1 == 0 and o.in_set[0]
    members = [c for c in range(5) if o.in_set[c]]
    assert (o.lo, o.hi) == (min(members), max(members))


def test_top1_always_in_set():
    o = official(np.array([0.1, 0.0, 0.0, 0.0, 0.0]), _cal(q=[0.0] * 5))
    assert o.in_set == [True, False, False, False, False] and (o.lo, o.hi) == (0, 0)
    o = official(np.array([0.0] * 5), _cal(q=[math.inf] * 5))
    assert all(o.in_set) and (o.lo, o.hi) == (0, 4)


def _run_seeds():
    if not RUNS.is_dir():
        return []
    return [
        pytest.param(r, s, id=f'{r.name}-s{s}')
        for r in discover_runs(RUNS)
        for s in r.seeds
        if r.weights_run and (r.path / f's{s}' / 'predictions.csv').is_file()
    ]


@pytest.mark.parametrize(('run', 'seed'), _run_seeds())
def test_matches_predictions_csv(run, seed):
    stored = load_logits(run.weights_run, seed, 'test')
    cal = load_calibration(run.path, seed, CLASSES)
    rows = list(csv.DictReader((run.path / f's{seed}' / 'predictions.csv').open()))
    for r in rows[::17]:
        i = find(stored, r['case'], r['joint'])
        o = official(stored['logits'][i], cal)
        assert CLASSES[o.top1] == int(r['pred_grade'])
        assert (CLASSES[o.lo], CLASSES[o.hi]) == (int(r['set_lo']), int(r['set_hi']))
        np.testing.assert_allclose(o.p, [float(r[f'p_{g}']) for g in CLASSES], atol=1e-12)
