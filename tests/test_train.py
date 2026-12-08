"""Stage 3: recipe components, lr schedules (golden values), reproducibility, outputs, resume and sync."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from thesis_final.config import compose
from thesis_final.evaluate.metrics import classification_metrics
from thesis_final.train.core import (
    build_optimizer,
    build_scheduler,
    class_counts,
    logit_adjustment,
    loss_fn,
    resolve_epochs,
    run_train,
    seed_complete,
    val_metrics,
    vit_layer_decay_groups,
)

from conftest import synthetic_overrides

GOLDEN = json.loads((Path(__file__).parent / 'golden' / 'lr_schedules.json').read_text())
CLASSES = (0, 1, 2, 3, 5)
TRAIN_COUNTS = np.array([10045, 1869, 536, 73, 165])  # RAM-H1200 v1 training class counts


def _simulate_lr(cfg, model, epochs: int) -> list[float]:
    opt = build_optimizer(model, cfg.train)
    sched = build_scheduler(opt, epochs, cfg.train)
    out = []
    for _ in range(epochs):
        opt.step()
        sched.step()
        out.append(opt.param_groups[-1]['lr'])
    return out


# ------------------------------------------------------------------ recipe


def test_resolved_epochs():
    assert resolve_epochs(50, 2000, -(-12688 // 32)) == 50
    assert resolve_epochs(1, 2000, 397) == 6
    assert resolve_epochs(2, 0, 3) == 2


def test_logit_adjustment_formula():
    for tau in (1.0, 0.5):
        prior = TRAIN_COUNTS / TRAIN_COUNTS.sum()
        expected = torch.from_numpy((tau * np.log(prior)).astype(np.float32))
        assert torch.equal(logit_adjustment(TRAIN_COUNTS, tau), expected)
    zero = logit_adjustment(np.array([5, 0, 1, 0, 0]), 1.0)  # empty classes are clipped to 1e-8
    assert zero.dtype == torch.float32 and zero[1] == np.float32(np.log(1e-8))


def test_loss_formula():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(32, 5, generator=g)
    labels = torch.randint(0, 5, (32,), generator=g)
    offset = logit_adjustment(TRAIN_COUNTS)
    per = torch.nn.functional.cross_entropy(logits + offset[None, :], labels, reduction='none')
    w = torch.rand(32, generator=g)
    assert torch.equal(loss_fn(logits, labels, offset, w), (per * w).sum() / w.sum())
    assert torch.equal(loss_fn(logits, labels, offset, torch.ones(32)), per.sum() / 32)
    # without weights: mean of the per-sample losses (not the fused 'mean' reduction, which may differ by 1 ULP)
    plain = torch.nn.functional.cross_entropy(logits, labels, reduction='none').mean()
    assert torch.equal(loss_fn(logits, labels), plain)


def test_val_metrics_agree_with_evaluation_metrics():
    rng = np.random.default_rng(0)
    gt = rng.choice(CLASSES, 500, p=[0.7, 0.15, 0.08, 0.03, 0.04])
    pred = rng.choice(CLASSES, 500)
    ours = val_metrics(gt, pred, CLASSES)
    ref = classification_metrics(gt.tolist(), pred.tolist(), list(CLASSES))
    for k in ('bacc4', 'bacc5', 'qwk', 'qwk4', 'macro_f1', 'mae_svdh', 'recall_ge2'):
        assert ours['mae' if k == 'mae_svdh' else k] == pytest.approx(ref[k], abs=1e-12), k


def test_class_counts():
    assert class_counts(np.array([0, 0, 4, 1]), 5).tolist() == [2, 1, 0, 0, 1]


def test_cosine_lr_schedule_golden():
    """ResNet-34: cosine over 50 epochs, eta_min = lr * 0.01 (golden values from the verified training run)."""
    cfg = compose(['profile=local'])
    ours = _simulate_lr(cfg, torch.nn.Linear(2, 5), 50)
    assert np.allclose(ours, GOLDEN['resnet34_cosine_50'], rtol=1e-15, atol=0)


def test_vit_warmup_layer_decay_schedule_golden():
    """ViT-S: 5 warm-up epochs (start factor 1e-3) then cosine; within 1 ULP across libm implementations."""
    import timm

    cfg = compose(['profile=local', 'backbone=vit_small'])
    assert (cfg.train.warmup, cfg.train.layer_decay) == (0.1, 0.75)
    model = timm.create_model('vit_small_patch16_224', pretrained=False, in_chans=1, num_classes=5)
    ours = _simulate_lr(cfg, model, 50)
    assert np.allclose(ours, GOLDEN['vit_small_warmup_cosine_50'], rtol=1e-15, atol=0)


def test_vit_layer_decay_groups():
    import timm

    model = timm.create_model('vit_small_patch16_224', pretrained=False, in_chans=1, num_classes=5)
    groups = vit_layer_decay_groups(model, 1e-4, 1e-3, 0.75)
    n_layers = len(model.blocks) + 2
    assert {g['lr'] for g in groups} == {1e-4 * 0.75 ** (n_layers - 1 - i) for i in range(n_layers)}
    assert max(g['lr'] for g in groups) == 1e-4  # the head keeps the base lr
    named = {id(p): n for n, p in model.named_parameters()}
    for g in groups:
        for p in g['params']:
            no_wd = p.ndim <= 1 or named[id(p)] in ('cls_token', 'pos_embed')
            assert g['weight_decay'] == (0.0 if no_wd else 1e-3)
    assert sum(len(g['params']) for g in groups) == len(list(model.parameters()))


# ------------------------------------------------------------------ training on synthetic data


def _train_cfg(data_root, extra=()):
    return compose([*synthetic_overrides(data_root), 'train.epochs=2', *extra])


def _assert_identical_runs(cfg, tmp_path: Path) -> None:
    for name in ('a', 'b'):
        run_train(cfg, tmp_path / name, log=lambda _: None)
    a = torch.load(tmp_path / 'a' / 's42' / 'model_best.pt', weights_only=True)
    b = torch.load(tmp_path / 'b' / 's42' / 'model_best.pt', weights_only=True)
    assert a['epoch'] == b['epoch'] and a['model'].keys() == b['model'].keys()
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])

    def rows(name):
        with open(tmp_path / name / 's42' / 'history.csv') as f:
            return [{k: v for k, v in r.items() if k != 'sec'} for r in csv.DictReader(f)]

    assert rows('a') == rows('b') and len(rows('a')) == cfg.train.epochs


def test_training_is_reproducible(synthetic_data, tmp_path):
    _assert_identical_runs(_train_cfg(synthetic_data), tmp_path)


@pytest.mark.skipif(os.environ.get('RUN_SLOW') != '1', reason='slow (spawns workers); run with RUN_SLOW=1')
def test_training_is_reproducible_with_workers(synthetic_data, tmp_path):
    _assert_identical_runs(_train_cfg(synthetic_data, ['train.workers=2']), tmp_path)


def test_outputs_resume_and_checkpoint_roundtrip(synthetic_data, tmp_path):
    from thesis_final.infer.core import load_checkpoint

    cfg = compose([*synthetic_overrides(synthetic_data, seeds='[42,7]')])
    info = run_train(cfg, tmp_path, log=lambda _: None)
    for seed in (42, 7):
        d = tmp_path / f's{seed}'
        assert seed_complete(d)
        meta = json.loads((d / 'train.json').read_text())
        assert meta['status'] == 'complete' and meta['n_train_joints'] == 96 and meta['resolved_epochs'] == 1
        assert meta['n_train_patients'] == 6 and sum(meta['train_class_counts']) == 96
        assert info[f's{seed}']['checkpoint_sha256'] == meta['checkpoint_sha256']
        _, ck = load_checkpoint(d / 'model_best.pt', cfg.backbone, 5)  # weights_only=True, strict
        assert ck['epoch'] == 0
    fc = [torch.load(tmp_path / f's{s}' / 'model_best.pt', weights_only=True)['model']['fc.weight'] for s in (42, 7)]
    assert not torch.equal(*fc)

    # a complete seed is skipped; an interrupted seed (status running) is trained again
    s7 = tmp_path / 's7' / 'train.json'
    s7.write_text(json.dumps(json.loads(s7.read_text()) | {'status': 'running'}))
    mtime42 = (tmp_path / 's42' / 'model_best.pt').stat().st_mtime_ns
    logs: list[str] = []
    run_train(cfg, tmp_path, log=logs.append)
    assert any('s42: training already complete' in m for m in logs)
    assert (tmp_path / 's42' / 'model_best.pt').stat().st_mtime_ns == mtime42
    assert seed_complete(tmp_path / 's7')


def test_patient_leak_is_rejected(synthetic_data, tmp_path):
    import shutil

    from thesis_final.train.core import TrainError, load_train_val

    root = tmp_path / 'data'
    shutil.copytree(synthetic_data, root)
    case = next(p for p in (root / 'train').iterdir() if p.is_dir())
    shutil.copytree(case, root / 'val' / case.name)
    ann_val = json.loads((root / 'val' / '_annotation_be_scores.json').read_text())
    ann_val[f'{case.name}.bmp'] = json.loads((root / 'train' / '_annotation_be_scores.json').read_text())[
        f'{case.name}.bmp'
    ]
    (root / 'val' / '_annotation_be_scores.json').write_text(json.dumps(ann_val))
    with pytest.raises(TrainError, match='leak'):
        load_train_val(compose([*synthetic_overrides(root), 'data.expected_counts.val=80']))


# ------------------------------------------------------------------ sync


def test_sync_command_and_failure_policy(tmp_path, monkeypatch):
    import subprocess

    from thesis_final import sync

    cfg = compose(['profile=colab'])
    run_dir = tmp_path / '261207000000_resnet34'
    assert sync.rclone_command(cfg, run_dir) == [
        'rclone', '--config', '/content/rclone.conf', 'copy', str(run_dir),
        'gdrive:thesis-final-repo/runs/261207000000_resnet34',
    ]  # fmt: skip
    calls = []
    monkeypatch.setattr(sync.shutil, 'which', lambda _: '/usr/bin/rclone')
    monkeypatch.setattr(
        sync.subprocess, 'run', lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 3, '', 'boom')
    )
    with pytest.raises(sync.SyncError, match='boom'):  # colab: sync is required
        sync.push_run(cfg, run_dir, log=lambda _: None)
    cfg.profile.sync.required = False
    assert sync.push_run(cfg, run_dir, log=lambda _: None) is False
    cfg.profile.sync.enabled = False
    assert sync.push_run(cfg, run_dir, log=lambda _: None) is False
    assert len(calls) == 2
    assert sync.push_run(compose(['profile=local']), run_dir, log=lambda _: None) is False  # local: off
