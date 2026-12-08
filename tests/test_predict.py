"""The ``predict`` command on synthetic data.

A small 2-seed run (``run``), then ``predict`` on all hands of the test split (the joints that run evaluated):
``s<seed>/predictions.csv`` must be byte-identical to the stage-6 output on the same machine. Without the
annotation file the result is the same except for an empty ``true_grade``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from thesis_final.cli import main

from conftest import synthetic_overrides

GRADES = [0, 1, 2, 3, 5]
ANNOTATION = '_annotation_be_scores.json'


def _rows(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope='module')
def model_run(synthetic_data, tmp_path_factory):
    root = tmp_path_factory.mktemp('runs')
    assert main(['run', *synthetic_overrides(synthetic_data, root, seeds='[42,7]'), 'run.name=model']) == 0
    (run_dir,) = root.iterdir()
    return root, run_dir, synthetic_data / 'test'


def _images(tmp: Path, test_dir: Path, with_annotation: bool) -> Path:
    ann = json.loads((test_dir / ANNOTATION).read_text())
    out = tmp / ('labelled' if with_annotation else 'unlabelled')
    out.mkdir()
    for c in ann:
        (out / Path(c).stem).symlink_to(test_dir / Path(c).stem)
    if with_annotation:
        (out / ANNOTATION).write_text(json.dumps(ann))
    return out


def _predict(root: Path, run_dir: Path, images: Path, name: str) -> Path:
    before = set(root.iterdir())
    assert main(['predict', 'profile=local', 'profile.workers=0', f'profile.runs_root={root}', f'run.name={name}',
                 '--model-run', str(run_dir), '--images', str(images)]) == 0  # fmt: skip
    (out,) = set(root.iterdir()) - before
    return out


def test_predict_matches_stage6_outputs(model_run, tmp_path):
    root, run_dir, test_dir = model_run
    out = _predict(root, run_dir, _images(tmp_path, test_dir, True), 'pred-lab')
    for seed in (42, 7):
        ref = (run_dir / f's{seed}' / 'predictions.csv').read_bytes()
        assert (out / f's{seed}' / 'predictions.csv').read_bytes() == ref, seed
    info = json.loads((out / 'predict.json').read_text())
    assert info['input']['n_joints'] == 64 and info['input']['n_labelled'] == 64
    assert info['per_seed']['s42']['T'] == json.loads((run_dir / 's42' / 'calibration.json').read_text())['T']

    ens, s42, s7 = (_rows(out / 'predictions_ensemble.csv'), _rows(out / 's42' / 'predictions.csv'),
                    _rows(out / 's7' / 'predictions.csv'))  # fmt: skip
    for e, a, b in zip(ens, s42, s7):
        assert int(e['set_lo']) == min(int(a['set_lo']), int(b['set_lo']))
        assert int(e['set_hi']) == max(int(a['set_hi']), int(b['set_hi']))
        assert int(e['set_size']) == GRADES.index(int(e['set_hi'])) - GRADES.index(int(e['set_lo'])) + 1
        assert (e['pred_s42'], e['pred_s7']) == (a['pred_grade'], b['pred_grade'])
        assert e['seeds_agree'] == str(a['pred_grade'] == b['pred_grade'])
        assert abs(sum(float(e[f'p_{g}']) for g in GRADES) - 1) < 1e-9


def test_predict_without_labels(model_run, tmp_path):
    root, run_dir, test_dir = model_run
    out = _predict(root, run_dir, _images(tmp_path, test_dir, False), 'pred-unlab')
    a, b = _rows(out / 's42' / 'predictions.csv'), _rows(run_dir / 's42' / 'predictions.csv')
    assert [r['case'] for r in a] == sorted(r['case'] for r in a)  # without the JSON: alphabetical

    def key(r):
        return r['case'], r['joint']

    assert {key(r): {**r, 'true_grade': ''} for r in b} == {key(r): r for r in a}
    assert json.loads((out / 'predict.json').read_text())['input']['n_labelled'] == 0


def test_predict_single_hand_folder_missing_joint_and_bad_override(model_run, tmp_path, capsys):
    root, run_dir, test_dir = model_run
    case = next(d for d in sorted(test_dir.iterdir()) if d.is_dir())
    hand = tmp_path / case.name
    hand.mkdir()
    for p in sorted(case.iterdir())[1:]:  # drop one joint
        (hand / p.name).symlink_to(p)
    (hand / 'notes.png').write_bytes(b'')
    out = _predict(root, run_dir, hand, 'pred-hand')
    info = json.loads((out / 'predict.json').read_text())['input']
    assert info['n_cases'] == 1 and len(info['missing_joints'][case.name]) == 1
    assert info['ignored_files'] == ['notes.png']

    assert main(['predict', 'backbone=vit_small', '--model-run', str(run_dir), '--images', str(hand)]) == 2
    assert 'rejected' in capsys.readouterr().err
