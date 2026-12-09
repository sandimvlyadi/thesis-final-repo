"""Stages 5-6: temperature scaling, grouped conformal prediction and evaluation (unit tests + golden values)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from thesis_final.calibrate.core import (
    aps_scores,
    calibrate,
    class_sources,
    fit_temperature,
    group_indices,
    prediction_range,
    q_emp,
    split_val,
    t_grid,
    temp_probs,
    thresholds,
)
from thesis_final.cli import main as cli_main
from thesis_final.config import ConfigError, compose
from thesis_final.evaluate.metrics import (
    BOOT_KEYS,
    calibration_metrics,
    classification_metrics,
    patient_bootstrap_ci,
    patient_bootstrap_ci_mean,
)
from thesis_final.evaluate.pipeline import run_evaluate
from thesis_final.logits import LogitsError, load_logits, save_logits

CLASSES = [0, 1, 2, 3, 5]


# ------------------------------------------------------------------ unit


def test_t_grid_values():
    grid = t_grid(0.4, 2.8, 0.1)
    assert grid == [0.4 + 0.1 * i for i in range(25)]  # includes e.g. 1.2000000000000002
    assert grid[8] == 1.2000000000000002


def test_q_emp_index_and_empty():
    vals = [i / 100 for i in range(20)]
    assert q_emp(vals, 0.10) == sorted(vals)[math.ceil(21 * 0.9) - 1]
    # rank ceil((n+1)(1-alpha)) > n: no finite threshold has the guarantee (n < 9 at alpha = 0.10)
    assert q_emp([0.3], 0.10) == math.inf
    assert q_emp([i / 10 for i in range(8)], 0.10) == math.inf
    assert q_emp([i / 10 for i in range(9)], 0.10) == 0.8  # n = 9: rank 9 = the largest value
    assert q_emp([], 0.10) == math.inf


def test_thresholds_dgcp_pools_only_rare_grades():
    # class 0: 12 joints, class 1: 12, classes 2-4: 4 each (rare). Groups {0}, {1}, {2, 3, 4}.
    labels = [0] * 12 + [1] * 12 + [2] * 4 + [3] * 4 + [4] * 4
    probs = [[0.6 if c == y else 0.1 for c in range(5)] for y in labels]
    groups = [[0], [1], [2, 3, 4]]
    th = thresholds(probs, labels, 0.10, 'dgcp', groups, min_class_n=10)
    per_class = thresholds(probs, labels, 0.10, 'mondrian_grade')
    assert th[:2] == per_class[:2]  # >= min_class_n: own threshold
    assert per_class[2:] == [math.inf] * 3  # 4 joints each: no finite threshold
    assert th[2] == th[3] == th[4] < math.inf  # pooled group of 12 joints
    assert class_sources(labels, 5, 'dgcp', 10) == ['class', 'class', 'group', 'group', 'group']
    assert class_sources(labels, 5, 'marginal') == ['all'] * 5
    with pytest.raises(ValueError, match='every class'):
        thresholds(probs, labels, 0.10, 'dgcp', [[0], [1]], min_class_n=10)


def test_group_indices_maps_svdh_grades():
    assert group_indices([[0], [1], [2, 3, 5]], [0, 1, 2, 3, 5]) == [[0], [1], [2, 3, 4]]


def test_groups_config_validation():
    cfg = compose(['profile=local'])
    assert cfg.calibrate.grouping == 'dgcp' and cfg.calibrate.min_class_n == 100
    assert [list(g) for g in cfg.calibrate.groups] == [[0], [1], [2, 3, 5]]
    with pytest.raises(ConfigError, match='calibrate.groups'):
        compose(['profile=local', 'calibrate.groups=[[0],[1],[2,3]]'])  # grade 5 missing
    with pytest.raises(ConfigError, match='calibrate.groups'):
        compose(['profile=local', 'calibrate.groups=[[0,1],[1],[2,3,5]]'])  # grade 1 twice
    with pytest.raises(ConfigError, match='min_class_n'):
        compose(['profile=local', 'calibrate.min_class_n=0'])


def test_aps_scores_cumulative_descending():
    s = aps_scores([0.1, 0.6, 0.3, 0.0, 0.0])
    assert s[1] == 0.6 and s[2] == 0.6 + 0.3 and s[0] == 0.6 + 0.3 + 0.1


def test_prediction_range_is_interval_with_top1():
    p = [0.5, 0.05, 0.4, 0.03, 0.02]  # set {0, 2} -> range [0, 2]
    s = aps_scores(p)
    th = [s[0], 0.0, s[2], 0.0, 0.0]
    assert prediction_range(p, th) == (0, 2)
    assert prediction_range(p, [0.0] * 5) == (0, 0)  # the top-1 class is always included


def test_score_tol_decides_boundary():
    p = [0.7, 0.2, 0.05, 0.03, 0.02]
    s = aps_scores(p)
    th = [math.nextafter(x, 0.0) for x in s]  # every threshold 1 ULP below its score
    assert prediction_range(p, th, tol=0.0) == (0, 0)
    assert prediction_range(p, th, tol=1e-9) == (0, 4)


def test_fit_temperature_prefers_first_minimum():
    logits = [[2.0, 0.0, 0.0, 0.0, 0.0]] * 4
    t, _ = fit_temperature(logits, [0, 0, 0, 0], t_grid(0.4, 2.8, 0.1))
    assert t == 0.4  # always right -> smallest T
    t, _ = fit_temperature(logits, [0, 1, 2, 3], t_grid(0.4, 2.8, 0.1))
    assert t == pytest.approx(2.8)


def test_classification_metrics_agree_with_sklearn():
    rng = np.random.default_rng(0)
    gt = rng.choice(CLASSES, 400, p=[0.6, 0.2, 0.1, 0.05, 0.05]).tolist()
    pred = [g if rng.random() < 0.6 else int(rng.choice(CLASSES)) for g in gt]
    m = classification_metrics(gt, pred, CLASSES)
    idx = {s: i for i, s in enumerate(CLASSES)}
    ti, pi = [idx[g] for g in gt], [idx[p] for p in pred]
    t4, p4 = [min(g, 3) for g in gt], [min(p, 3) for p in pred]
    assert m['bacc5'] == pytest.approx(balanced_accuracy_score(ti, pi))
    assert m['bacc4'] == pytest.approx(balanced_accuracy_score(t4, p4))
    assert m['qwk'] == pytest.approx(cohen_kappa_score(ti, pi, weights='quadratic'))
    assert m['qwk4'] == pytest.approx(cohen_kappa_score(t4, p4, weights='quadratic'))
    assert m['macro_f1'] == pytest.approx(f1_score(ti, pi, average='macro'))
    assert m['mae'] == pytest.approx(np.mean(np.abs(np.array(ti) - pi)))
    assert m['mae_svdh'] == pytest.approx(np.mean(np.abs(np.array(gt) - pred)))
    g, p = np.array(gt), np.array(pred)
    assert m['acc'] == pytest.approx(np.mean(g == p))
    assert m['w1_acc'] == pytest.approx(np.mean(np.abs(g - p) <= 1))
    assert m['pn_sen'] == pytest.approx(np.mean(p[g > 0] > 0))
    assert m['pn_acc'] == pytest.approx(np.mean((g > 0) == (p > 0)))


def test_benchmark_metrics_reproduce_ram_h1200_table():
    """MedMamba confusion matrix (Fig. 5 of arXiv:2605.05616) -> the values of its Tables 4 and 11."""
    cm = [[2746, 306, 53, 8, 5], [491, 182, 38, 1, 5], [211, 93, 39, 4, 4], [3, 11, 7, 1, 3], [3, 9, 12, 9, 28]]
    gt = [CLASSES[i] for i, row in enumerate(cm) for j, c in enumerate(row) for _ in range(c)]
    pred = [CLASSES[j] for i, row in enumerate(cm) for j, c in enumerate(row) for _ in range(c)]
    m = classification_metrics(gt, pred, CLASSES)
    assert len(gt) == 4272
    assert round(m['qwk'], 4) == 0.4521  # Table 11 (Table 4: 0.4522)
    assert round(m['mae_svdh'], 4) == 0.3961
    assert round(100 * m['acc'], 2) == 70.13
    assert round(100 * m['w1_acc'], 2) == 92.11
    assert round(100 * m['pn_acc'], 2) == 74.72
    # BACC 34.91 and P/N-SEN 38.73 in Table 4; the confusion matrix gives 34.89 and 38.65
    assert 100 * m['bacc5'] == pytest.approx(34.91, abs=0.05)
    assert 100 * m['pn_sen'] == pytest.approx(38.73, abs=0.1)


def test_bootstrap_ci_of_mean_over_seeds():
    rng = np.random.default_rng(1)
    pats = [f'P{i // 16}' for i in range(320)]
    gt = rng.choice(CLASSES, 320, p=[0.6, 0.2, 0.1, 0.05, 0.05]).tolist()
    preds = [[g if rng.random() < 0.6 else int(rng.choice(CLASSES)) for g in gt] for _ in range(3)]
    one = patient_bootstrap_ci(pats, gt, preds[0], CLASSES, 50)
    same = patient_bootstrap_ci_mean(pats, gt, [preds[0]], CLASSES, 50)
    assert one == same  # a single seed: the CI of the mean is the per-seed CI
    ci = patient_bootstrap_ci_mean(pats, gt, preds, CLASSES, 50)
    assert set(ci) == set(BOOT_KEYS)
    mean_qwk = np.mean([classification_metrics(gt, p, CLASSES)['qwk'] for p in preds])
    assert ci['qwk'][0] < mean_qwk < ci['qwk'][1]
    with pytest.raises(ValueError):
        patient_bootstrap_ci_mean(pats, gt, [preds[0][:-1]], CLASSES, 5)


def test_calibration_metrics_perfect_onehot():
    probs = [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0]]
    assert calibration_metrics(probs, [0, 2]) == {'nll': 0.0, 'brier': 0.0, 'ece': 0.0, 'cw_ece': 0.0}


def test_score_tol_config_validation():
    assert compose(['profile=local']).calibrate.score_tol == 1e-9
    assert compose(['profile=local', 'calibrate.score_tol=0']).calibrate.score_tol == 0.0
    with pytest.raises(ConfigError, match='score_tol'):
        compose(['profile=local', 'calibrate.score_tol=-1e-9'])


# ------------------------------------------------------------------ synthetic logits


def _fake_split(path: Path, n_patients: int, rng: np.random.Generator) -> None:
    rows = []
    for p in range(n_patients):
        for j in ('R', 'U', 'IP', 'MCP-I'):
            y = int(rng.choice(5, p=[0.55, 0.2, 0.1, 0.05, 0.1]))
            rows.append((f'JP_X_P{p:04d}_20200101_1_L', f'X_P{p:04d}', j, y))
    labels = np.array([r[3] for r in rows])
    logits = rng.normal(0, 1, (len(rows), 5)).astype(np.float32)
    logits[np.arange(len(rows)), labels] += 1.5
    gt = np.array([CLASSES[y] for y in labels])
    save_logits(path, logits, labels, gt, gt, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])


@pytest.fixture
def fake_logits(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    for seed in (42, 1337):
        d = tmp_path / 'logits' / f's{seed}'
        d.mkdir(parents=True)
        _fake_split(d / 'val_logits.npz', 30, rng)
        _fake_split(d / 'test_logits.npz', 40, rng)
    return tmp_path / 'logits'


def test_load_logits_rejects_inconsistent_gt(tmp_path: Path):
    path = tmp_path / 'bad.npz'
    save_logits(path, np.zeros((2, 5)), [0, 4], [0, 4], [0, 0], ['a', 'a'], ['p', 'p'], ['R', 'U'])  # 4 -> grade 5
    with pytest.raises(LogitsError, match='do not match'):
        load_logits(path)


def test_calibrate_uses_val_halves_only(fake_logits: Path):
    val = load_logits(fake_logits / 's42' / 'val_logits.npz')
    tune_idx, cal_idx, tune_p, cal_p = split_val(val)
    patients = sorted(set(val.patient))
    assert tune_p == patients[::2] and cal_p == patients[1::2]
    assert sorted(tune_idx + cal_idx) == list(range(len(val)))
    cal = calibrate(val, compose(['profile=local']).calibrate)
    assert cal['T'] in t_grid(0.4, 2.8, 0.1) and len(cal['q_grade']) == 5
    assert cal['n_tune'] == len(tune_idx) and cal['score_tol'] == 1e-9
    assert temp_probs(val.logits[:1], cal['T'])[0] == pytest.approx(
        temp_probs([[x / cal['T'] for x in val.logits[0]]], 1.0)[0]
    )


def test_run_evaluate_golden_values(fake_logits: Path, tmp_path: Path):
    """Regression values for fixed synthetic logits (pure-Python arithmetic, identical on every platform)."""
    out = tmp_path / 'run'
    out.mkdir()
    res = run_evaluate(compose(['profile=local', 'run.seeds=[42,1337]']), fake_logits, out, log=lambda *_: None)
    assert res['temperature']['per_seed'] == {'s42': 0.7000000000000001, 's1337': 0.6000000000000001}
    cp = res['conformal']['per_seed']
    # default grouping = dgcp: on these 60 calibration joints every grade has < min_class_n = 100, so all use their
    # group threshold; s42 has only 6 joints of grade 1 (< 9), so its threshold is inf (grade 1 is always in the set)
    assert cp['s42']['set_size_counts'] == {'1': 4, '2': 14, '3': 25, '4': 67, '5': 50}
    assert cp['s1337']['set_size_counts'] == {'1': 2, '2': 3, '3': 10, '4': 51, '5': 94}
    assert cp['s42']['quantiles_per_grade']['1'] == math.inf
    assert (cp['s42']['marginal_coverage'], cp['s1337']['marginal_coverage']) == (0.9625, 0.99375)
    cls = res['classification']['mean']
    assert cls['bacc4'] == pytest.approx(0.6419165488846899, abs=1e-15)
    assert cls['qwk'] == pytest.approx(0.5604932873193194, abs=1e-15)


def test_run_evaluate_outputs(fake_logits: Path, tmp_path: Path):
    cfg = compose(['profile=local', 'run.seeds=[42,1337]', 'evaluate.n_boot=20'])
    out = tmp_path / 'run'
    out.mkdir()
    res = run_evaluate(cfg, fake_logits, out, log=lambda *_: None)
    for s in ('s42', 's1337'):
        assert {p.name for p in (out / s).iterdir()} == {'calibration.json', 'predictions.csv'}
        cal = json.loads((out / s / 'calibration.json').read_text())
        assert res['temperature']['per_seed'][s] == cal['T']
    header = (out / 's42' / 'predictions.csv').read_text().splitlines()[0].split(',')
    assert header == ['case', 'patient', 'joint', 'pred_grade', 'p_0', 'p_1', 'p_2', 'p_3', 'p_5',
                      'set_lo', 'set_hi', 'set_size', 'true_grade']  # fmt: skip
    assert set(res['bootstrap_ci']['s42']) == set(BOOT_KEYS)
    assert res['bootstrap_ci_mean'] is None  # the fake seeds have different test joints
    report = (out / 'report.md').read_text()
    assert report.startswith('# Evaluation results')
    assert '## RAM-H1200 benchmark protocol' in report and '| mean, 95% CI |' not in report


def test_run_evaluate_ci_of_mean_over_seeds(fake_logits: Path, tmp_path: Path):
    shutil.copy(fake_logits / 's42' / 'test_logits.npz', fake_logits / 's1337' / 'test_logits.npz')
    cfg = compose(['profile=local', 'run.seeds=[42,1337]', 'evaluate.n_boot=20'])
    out = tmp_path / 'run'
    out.mkdir()
    res = run_evaluate(cfg, fake_logits, out, log=lambda *_: None)
    assert set(res['bootstrap_ci_mean']) == set(BOOT_KEYS)
    assert '| mean, 95% CI |' in (out / 'report.md').read_text()


def test_cli_evaluate_creates_run_dir(fake_logits: Path, tmp_path: Path, capsys):
    runs = tmp_path / 'runs'
    rc = cli_main(['evaluate', '--logits-dir', str(fake_logits), 'profile=local', 'run.seeds=[42,1337]',
                   'run.name=fake', f'profile.runs_root={runs}'])  # fmt: skip
    assert rc == 0
    (run_dir,) = runs.iterdir()
    assert run_dir.name.endswith('_fake')
    assert {'config.yaml', 'env.json', 'results.json', 'report.md', 's42', 's1337'} <= {
        p.name for p in run_dir.iterdir()
    }
    rc = cli_main(['evaluate', '--logits-dir', str(fake_logits), 'profile=local', 'run.seeds=[7]',
                   f'profile.runs_root={runs}'])  # fmt: skip
    assert rc == 2 and 'seed 7' in capsys.readouterr().err
    assert len(list(runs.iterdir())) == 1  # failed before a run folder was created
