"""Appendix variants of stages 5-6 (RUNBOOK section 11): LAC/RAPS scores, the raw set, no calibration, vector
scaling. The defaults must stay the final model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from test_calibrate_eval import fake_logits  # noqa: F401  (fixture)

from thesis_final.calibrate.core import (
    aps_scores,
    cal_probs,
    calibrate,
    class_scores,
    fit_vector,
    nll_at,
    prediction_range,
    prediction_set,
    temp_probs,
    thresholds,
    vector_probs,
)
from thesis_final.config import ConfigError, compose
from thesis_final.evaluate.metrics import conformal_metrics
from thesis_final.evaluate.pipeline import run_evaluate
from thesis_final.logits import load_logits

CLASSES = [0, 1, 2, 3, 5]
P = [0.5, 0.05, 0.3, 0.1, 0.05]  # ranks: 0, 2, 3, then 1 and 4 (tie: the lower index first)


def test_defaults_are_the_final_model():
    c = compose(['profile=local']).calibrate
    assert (c.method, c.score, c.output) == ('ts', 'aps', 'range')
    assert (c.raps_lambda, c.raps_kreg) == (0.01, 1)


@pytest.mark.parametrize(
    'override',
    ['calibrate.method=dirichlet', 'calibrate.score=naive', 'calibrate.output=interval', 'calibrate.raps_lambda=-0.1'],
)
def test_variant_config_validation(override):
    with pytest.raises(ConfigError):
        compose(['profile=local', override])


def test_class_scores():
    assert class_scores(P, 'aps') == aps_scores(P)
    assert class_scores(P, 'lac') == pytest.approx([0.5, 0.95, 0.7, 0.9, 0.95])
    raps = class_scores(P, 'raps', raps_lambda=0.1, raps_kreg=1)
    aps = aps_scores(P)
    # rank 1 (class 0) has no penalty; ranks 2..5 get 0.1 * (rank - 1)
    assert raps == pytest.approx([aps[0], aps[1] + 0.3, aps[2] + 0.1, aps[3] + 0.2, aps[4] + 0.4])
    assert class_scores(P, 'raps', raps_lambda=0.0, raps_kreg=1) == aps
    with pytest.raises(ValueError):
        class_scores(P, 'naive')


def test_prediction_set_may_have_a_gap_and_range_closes_it():
    th = [0.85] * 5  # APS: class 0 0.5, class 2 0.8, class 3 0.9 -> set {0, 2}
    assert prediction_set(P, th) == [0, 2]
    assert prediction_range(P, th) == (0, 2)
    assert prediction_set(P, [0.0] * 5, score='lac') == [0]  # the top-1 class is always included


def test_thresholds_follow_the_score():
    probs = [[0.7, 0.1, 0.1, 0.05, 0.05], [0.2, 0.6, 0.1, 0.05, 0.05]] * 10
    labels = [0, 1] * 10
    lac = thresholds(probs, labels, 0.10, 'marginal', score='lac')
    assert lac == [pytest.approx(0.4)] * 5  # all LAC scores of the true class are 0.3 or 0.4
    assert thresholds(probs, labels, 0.10, 'marginal') == [pytest.approx(0.7)] * 5  # APS: 0.7 or 0.6


def test_conformal_metrics_set_output_counts_gaps():
    probs, labels, gt = [P, P], [2, 1], [2, 1]
    th = [0.85] * 5
    rng = conformal_metrics(probs, labels, gt, th, CLASSES)
    raw = conformal_metrics(probs, labels, gt, th, CLASSES, output='set')
    assert rng['mean_set_size'] == 3 and rng['marginal_coverage'] == 1.0  # [0, 2] contains grade 1
    assert raw['mean_set_size'] == 2 and raw['marginal_coverage'] == 0.5  # {0, 2} does not
    assert raw['noncontiguous_share'] == 1.0 and 'noncontiguous_share' not in rng


def test_fit_vector_lowers_the_nll_and_recovers_a_scale():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, (4000, 5))
    w_true, b_true = np.array([0.5, 0.8, 1.0, 0.6, 0.4]), np.array([0.3, -0.2, 0.0, 0.1, -0.4])
    z = x * w_true + b_true
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = [int(rng.choice(5, p=row)) for row in p]
    w, b, nll = fit_vector(x.tolist(), y)
    assert nll < nll_at(x.tolist(), y, 1.0)
    assert np.allclose(w, w_true, atol=0.1)
    assert np.allclose(np.array(b) - np.mean(b), b_true - b_true.mean(), atol=0.15)  # b is shift-invariant
    assert vector_probs([[0.0] * 5], [1.0] * 5, [0.0] * 5)[0] == pytest.approx([0.2] * 5)


def test_calibrate_methods(fake_logits: Path):  # noqa: F811
    val = load_logits(fake_logits / 's42' / 'val_logits.npz')
    ts = calibrate(val, compose(['profile=local']).calibrate)
    none = calibrate(val, compose(['profile=local', 'calibrate.method=none']).calibrate)
    vec = calibrate(val, compose(['profile=local', 'calibrate.method=vector']).calibrate)
    assert ts['method'] == 'ts' and 'vs_w' not in ts
    assert none['T'] == 1.0 and none['tune_nll'] >= ts['tune_nll']
    assert vec['T'] is None and len(vec['vs_w']) == len(vec['vs_b']) == 5
    assert vec['tune_nll'] <= ts['tune_nll'] + 1e-9  # TS is a special case of vector scaling
    assert cal_probs(val.logits[:3], ts) == temp_probs(val.logits[:3], ts['T'])
    assert cal_probs(val.logits[:3], vec) == vector_probs(val.logits[:3], vec['vs_w'], vec['vs_b'])


@pytest.mark.parametrize(
    'overrides',
    [
        ['calibrate.score=lac'],
        ['calibrate.score=raps'],
        ['calibrate.output=set'],
        ['calibrate.method=none'],
        ['calibrate.method=vector'],
    ],
)
def test_run_evaluate_variants(fake_logits: Path, tmp_path: Path, overrides):  # noqa: F811
    cfg = compose(['profile=local', 'run.seeds=[42,1337]', *overrides])
    out = tmp_path / 'run'
    out.mkdir()
    res = run_evaluate(cfg, fake_logits, out, log=lambda *_: None)
    cov = res['conformal']['mean']['marginal_coverage']
    assert 0.0 < cov <= 1.0 and not math.isnan(cov)
    cal = json.loads((out / 's42' / 'calibration.json').read_text())
    for key, value in (o.removeprefix('calibrate.').split('=') for o in overrides):
        assert str(cal[key]) == value
    header = (out / 's42' / 'predictions.csv').read_text().splitlines()[0].split(',')
    assert ('set_members' in header) == ('calibrate.output=set' in overrides)
    if 'calibrate.method=vector' in overrides:
        assert res['temperature']['mean'] is None
        assert '| s42 | — |' in (out / 'report.md').read_text()


def test_cli_evaluate_vector_scaling(fake_logits: Path, tmp_path: Path, capsys):  # noqa: F811
    from thesis_final.cli import main as cli_main

    runs = tmp_path / 'runs'
    rc = cli_main(
        [
            'evaluate',
            '--logits-dir',
            str(fake_logits),
            'profile=local',
            'run.seeds=[42,1337]',
            'run.name=vec',
            f'profile.runs_root={runs}',
            'calibrate.method=vector',
        ]
    )
    assert rc == 0 and ' T=- ' in capsys.readouterr().out
