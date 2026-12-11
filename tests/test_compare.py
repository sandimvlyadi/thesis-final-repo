"""compare: paired patient-level bootstrap between run folders and against the benchmark, Holm correction."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest

from thesis_final.cli import main
from thesis_final.compare import CompareError, holm, run_compare
from thesis_final.compare.core import boot_p, run_label

CLASSES = [0, 1, 2, 3, 5]
SEEDS = [1, 2]


def _truth(n_patients: int = 30, joints: int = 8, seed: int = 0) -> list[tuple[str, str, str, int]]:
    rng = random.Random(seed)
    rows = []
    for p in range(n_patients):
        for j in range(joints):
            rows.append((f'P{p:03d}_L', f'J{j}', f'P{p:03d}', rng.choice(CLASSES)))
    return rows


def _write_run(root: Path, name: str, truth, predict, rng_seed: int = 0) -> Path:
    """predict(true_grade, rng) -> predicted grade."""
    run = root / name
    for s in SEEDS:
        rng = random.Random(1000 * s + rng_seed)
        (run / f's{s}').mkdir(parents=True)
        with open(run / f's{s}' / 'predictions.csv', 'w', newline='') as f:
            cols = ['case', 'joint', 'patient', 'true_grade', 'pred_grade', 'set_lo', 'set_hi', 'set_size']
            w = csv.writer(f)
            w.writerow(cols + [f'p_{g}' for g in CLASSES])
            for case, joint, patient, t in truth:
                pred = predict(t, rng)
                w.writerow([case, joint, patient, t, pred, pred, pred, 1] + [0.2] * len(CLASSES))
    (run / 'results.json').write_text(json.dumps({'seeds': SEEDS}))
    return run


def _perfect(t, rng):
    return t


def _noisy(t, rng):
    return t if rng.random() < 0.4 else rng.choice(CLASSES)


def test_holm_matches_hand_computation():
    # sorted p: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_boot_p_floor_and_null():
    assert boot_p(np.full(999, 0.3), 999) == pytest.approx(1 / 1000)
    assert boot_p(np.zeros(100), 100) == 1.0
    assert boot_p(np.array([-1.0, 1.0] * 50), 100) == 1.0


def test_run_label_strips_timestamp():
    assert run_label(Path('runs/261210212641_done_rtx_final')) == 'done_rtx_final'
    assert run_label(Path('runs/final')) == 'final'


def test_identical_runs_have_zero_difference(tmp_path):
    truth = _truth()
    a = _write_run(tmp_path, '261210000000_a', truth, _noisy)
    b = _write_run(tmp_path, '261210000001_b', truth, _noisy)  # same rng_seed -> same predictions
    r = run_compare(a, [b], benchmark=False, n_boot=100)
    rows = r['families'][0]['rows']
    assert all(row['diff'] == 0 and row['p'] == 1.0 and row['p_holm'] == 1.0 for row in rows)
    assert (a / 'compare' / 'compare.json').is_file() and (a / 'compare' / 'compare.md').is_file()
    assert r['n_patients'] == 30 and r['n_joints'] == 240
    assert r['families'][0]['other'] == 'b'


def test_better_run_is_detected_and_benchmark_families_are_separate(tmp_path):
    truth = _truth()
    good = _write_run(tmp_path, 'good', truth, _perfect)
    bad = _write_run(tmp_path, 'bad', truth, _noisy, rng_seed=7)
    r = run_compare(good, [bad], n_boot=200)
    assert [f['kind'] for f in r['families']] == ['paired', 'benchmark', 'benchmark']
    rows = {row['metric']: row for row in r['families'][0]['rows']}
    assert rows['qwk']['diff'] > 0 and rows['qwk']['base_better'] and rows['qwk']['p_holm'] < 0.05
    assert rows['mae_svdh']['diff'] < 0 and rows['mae_svdh']['base_better']
    assert 'p_holm_all' in rows['qwk']
    assert all('p_holm_all' not in row for f in r['families'][1:] for row in f['rows'])
    md = (good / 'compare' / 'compare.md').read_text()
    assert '## good vs bad' in md and '## good vs ResNet' in md and '## good vs MedMamba' in md


def test_runs_on_different_joints_are_refused(tmp_path):
    a = _write_run(tmp_path, 'a', _truth(seed=0), _perfect)
    b = _write_run(tmp_path, 'b', _truth(seed=1), _perfect)
    with pytest.raises(CompareError, match='same test joints'):
        run_compare(a, [b], benchmark=False, n_boot=10)


def test_nothing_to_compare_is_refused(tmp_path):
    a = _write_run(tmp_path, 'a', _truth(), _perfect)
    with pytest.raises(CompareError, match='nothing to compare'):
        run_compare(a, [], benchmark=False, n_boot=10)


def test_cli_compare(tmp_path, capsys):
    truth = _truth()
    good = _write_run(tmp_path, 'good', truth, _perfect)
    bad = _write_run(tmp_path, 'bad', truth, _noisy, rng_seed=7)
    out = tmp_path / 'cmp'
    code = main(['compare', '--base', str(good), '--vs', str(bad), '--n-boot', '50', '--out', str(out)])
    assert code == 0
    assert (out / 'compare.md').is_file()
    assert 'good vs bad: significant after Holm' in capsys.readouterr().out


def test_cli_compare_missing_run(tmp_path):
    assert main(['compare', '--base', str(tmp_path / 'nope')]) == 2
