"""Stage 2: confidence-split weights (CSV format, load mode, OOF compute mode with per-fold resume)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from thesis_final.config import compose
from thesis_final.data.dataset import load_split
from thesis_final.noise.core import (
    ConfidenceSplitError,
    apply_weights,
    assign_folds,
    confidence_weights,
    md5_file,
    prepare_weights,
    read_conf_split,
    write_conf_split,
)
from thesis_final.train.core import TrainError, load_train_val, run_train

from conftest import synthetic_overrides

GRADES = (0, 1, 2, 3, 5)
GOLDEN_CSV_MD5 = '19ec8937a71d836bfaa80ef1d95b2163'  # pins the CSV format (see test_weights_rule_and_csv_golden)


def _write(path: Path, rows: list[list]) -> Path:
    with open(path, 'w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows([['case', 'joint', 'keep', 'score', 'weight'], *rows])
    return path


# ------------------------------------------------------------------ weights and CSV


def test_weights_rule_and_csv_golden(tmp_path):
    rng = np.random.default_rng(5)
    n = 400
    labels = rng.choice(5, n, p=[0.6, 0.2, 0.1, 0.05, 0.05])
    probs = rng.dirichlet(np.ones(5), n).astype(np.float32)
    self_conf = probs[np.arange(n), labels]
    w = confidence_weights(self_conf, labels, 5, 0.15, 0.25)
    for c in range(5):  # per class: self-confidence <= its 15% quantile -> 0.25
        m = labels == c
        q = np.quantile(self_conf[m], 0.15)
        assert np.array_equal(w[m] == 0.25, self_conf[m] <= q)
    assert set(np.unique(w)) == {0.25, 1.0} and int((w < 1).sum()) == 61
    recs = [{'case': f'JP_SYN_P{i // 16:04d}_20200101_{i // 16}_L', 'joint': f'J{i % 16}', 'score': GRADES[labels[i]]}
            for i in range(n)]  # fmt: skip
    path = tmp_path / 'c.csv'
    assert write_conf_split(path, recs, w) == GOLDEN_CSV_MD5 == md5_file(path)
    table = read_conf_split(path, GOLDEN_CSV_MD5)
    out = apply_weights(recs, table)
    assert [r['weight'] for r in out] == w.tolist()
    with pytest.raises(ConfidenceSplitError, match='MD5'):
        read_conf_split(path, '0' * 32)
    with pytest.raises(ConfidenceSplitError, match='CSV contains'):  # extra joints without limit
        apply_weights(recs[:10], table)
    assert len(apply_weights(recs[:10], table, allow_extra=True)) == 10


@pytest.mark.parametrize(
    'row, msg', [(['C', 'R', 'False', '0', '1.0'], 'keep'), (['C', 'R', 'True', '0', '0.0'], 'weight')]
)
def test_read_conf_split_rejects(tmp_path, row, msg):
    with pytest.raises(ConfidenceSplitError, match=msg):
        read_conf_split(_write(tmp_path / 'x.csv', [row]))


def test_read_conf_split_rejects_duplicate_and_missing_column(tmp_path):
    with pytest.raises(ConfidenceSplitError, match='duplicate'):
        read_conf_split(_write(tmp_path / 'd.csv', [['C', 'R', 'True', '0', '1.0']] * 2))
    (tmp_path / 'm.csv').write_text('case,joint,weight\nC,R,1.0\n')
    with pytest.raises(ConfidenceSplitError, match='missing columns'):
        read_conf_split(tmp_path / 'm.csv')


def test_apply_weights_rejects_missing_and_relabel():
    rec = [{'case': 'C', 'joint': 'R', 'score': 1}, {'case': 'C', 'joint': 'U', 'score': 0}]
    with pytest.raises(ConfidenceSplitError, match='not in the CSV'):
        apply_weights(rec, {('C', 'R'): (1, 0.25)})
    with pytest.raises(ConfidenceSplitError, match='relabelling'):
        apply_weights(rec, {('C', 'R'): (2, 0.25), ('C', 'U'): (0, 1.0)})
    assert [r['weight'] for r in apply_weights(rec, {('C', 'R'): (1, 0.25), ('C', 'U'): (0, 1.0)})] == [0.25, 1.0]


def test_assign_folds_rule():
    rows = [{'patient': f'C_P{p:04d}'} for p in range(23) for _ in range(3)]
    folds = assign_folds(rows, 5, 42)
    patients = sorted({r['patient'] for r in rows})
    perm = np.random.default_rng(42).permutation(patients)
    ref = {p: i % 5 for i, p in enumerate(perm)}
    assert folds.tolist() == [ref[r['patient']] for r in rows]
    assert (np.bincount(folds, minlength=5) > 0).all()
    with pytest.raises(ConfidenceSplitError, match='patients'):
        assign_folds(rows[:9], 5, 42)


# ------------------------------------------------------------------ load mode


def test_load_mode_needs_run_dir_and_copies_csv(synthetic_data, tmp_path):
    base = synthetic_overrides(synthetic_data)
    records = load_split(compose(base), 'train')
    weights = np.where(np.arange(len(records)) % 10 == 0, 0.25, 1.0).astype(np.float32)
    md5 = write_conf_split(tmp_path / 'weights.csv', records, weights)
    cfg = compose([*base, 'confidence_split.mode=load', f'confidence_split.path={tmp_path / "weights.csv"}',
                   f'confidence_split.md5={md5}'])  # fmt: skip
    with pytest.raises(TrainError, match='run folder'):
        load_train_val(cfg)
    run = tmp_path / 'run'
    train_ds, _ = load_train_val(cfg, run, log=lambda _: None)
    assert int((train_ds.weights == 0.25).sum()) == 10 and train_ds.weights.dtype == np.float32
    summary = json.loads((run / 'confidence_split' / 'confidence_split.json').read_text())
    assert summary['md5'] == md5 and summary['n_low_weight'] == 10
    # resume: the copy in the run folder is used, the source path is not read again
    cfg.confidence_split.path = str(tmp_path / 'does-not-exist.csv')
    logs: list[str] = []
    train_ds2, _ = load_train_val(cfg, run, log=logs.append)
    assert np.array_equal(train_ds.weights, train_ds2.weights) and any('reusing' in m for m in logs)

    info = run_train(cfg, run, log=lambda _: None)  # weighted training
    assert info['s42']['weighted_samples'] and info['s42']['n_low_weight'] == 10


# ------------------------------------------------------------------ compute mode (OOF)


def _oof_cfg(data_root, extra=()):
    return compose([*synthetic_overrides(data_root), 'confidence_split.mode=compute',
                    'confidence_split.oof.min_epochs=1', 'confidence_split.oof.min_steps=1',
                    'confidence_split.oof.workers=0', 'confidence_split.oof.batch_size=16', *extra])  # fmt: skip


def test_oof_resume_per_fold_gives_same_probs(synthetic_data, tmp_path):
    cfg = _oof_cfg(synthetic_data)
    rec = load_split(cfg, 'train')
    out = prepare_weights(cfg, tmp_path, rec, log=lambda _: None)
    stage = tmp_path / 'confidence_split'
    probs = np.load(stage / 'oof_probs.npz')['probs']
    assert probs.shape == (96, 5) and np.allclose(probs.sum(1), 1, atol=1e-5)
    summary = json.loads((stage / 'confidence_split.json').read_text())
    assert sum(r['weight'] < 1 for r in out) == summary['n_low_weight'] > 0

    # fold 3 interrupted (status running), fold 4 not started, summary not written yet
    for name in ('confidence_split.json', 'conf_split.csv', 'oof_probs.npz', 'fold4.json', 'fold4.npz', 'fold4_rng.pt'):
        (stage / name).unlink()
    (stage / 'fold3.json').write_text(json.dumps({'status': 'running'}))
    logs: list[str] = []
    prepare_weights(cfg, tmp_path, rec, log=logs.append)
    assert sum('already complete, skipped' in m for m in logs) == 3
    assert np.array_equal(np.load(stage / 'oof_probs.npz')['probs'], probs)


def test_compute_then_train_uses_weights(synthetic_data, tmp_path):
    cfg = _oof_cfg(synthetic_data)
    info = run_train(cfg, tmp_path, log=lambda _: None)
    n_low = json.loads((tmp_path / 'confidence_split' / 'confidence_split.json').read_text())['n_low_weight']
    assert n_low > 0 and info['s42']['n_low_weight'] == n_low and info['s42']['confidence_split'] == 'compute'
    assert torch.load(tmp_path / 's42' / 'model_best.pt', weights_only=True)['epoch'] == 0


@pytest.mark.parametrize('catalog', [True, False])
def test_oof_schedule_follows_catalog_for_vit(catalog):
    from thesis_final.models.registry import build_model
    from thesis_final.noise.core import oof_optimizer_scheduler

    cfg = compose(
        ['profile=local', 'backbone=vit_small', f'confidence_split.oof.use_catalog_schedule={str(catalog).lower()}']
    )
    model = build_model(cfg.backbone, 5, pretrained=False)
    opt, sched = oof_optimizer_scheduler(model, cfg, 30)
    lrs = sorted({g['lr'] for g in opt.param_groups})
    if catalog:  # vit_small: layer decay 0.75 + warm-up 0.1 (3 epochs)
        assert len(lrs) > 1 and type(sched).__name__ == 'SequentialLR'
    else:
        assert len(opt.param_groups) == 1 and type(sched).__name__ == 'CosineAnnealingLR'
        assert sched.eta_min == 1e-6
