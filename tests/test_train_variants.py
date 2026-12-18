"""Appendix arms of stage 3 (RUNBOOK section 12): CORN head, softmax + auxiliary CORN head, class weights and a
balanced sampler. The defaults must stay the final model."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from thesis_final.config import ConfigError, compose
from thesis_final.data.dataset import make_train_loader
from thesis_final.infer.core import load_checkpoint, predict_logits
from thesis_final.train.core import (
    balanced_sample_weights,
    class_logits,
    class_weight_vector,
    corn_logit_adjustment,
    corn_loss,
    head_loss,
    loss_fn,
    n_outputs,
    run_train,
)

from conftest import synthetic_overrides

K = 5


def test_defaults_are_the_final_model():
    t = compose(['profile=local']).train
    assert (t.head, t.class_weight, t.sampler, t.corn_weight) == ('softmax', 'none', 'shuffle', 0.5)


@pytest.mark.parametrize(
    'override', ['train.head=coral', 'train.class_weight=sqrt', 'train.sampler=undersample', 'train.corn_weight=-1']
)
def test_variant_config_validation(override):
    with pytest.raises(ConfigError):
        compose(['profile=local', override])


def test_n_outputs():
    assert [n_outputs(h, K) for h in ('softmax', 'corn', 'softmax_corn')] == [5, 4, 9]


def test_class_logits():
    out = torch.randn(3, 5)
    assert class_logits(out, 'softmax', K) is out
    hyb = torch.randn(3, 9)
    assert torch.equal(class_logits(hyb, 'softmax_corn', K), hyb[:, :5])
    # CORN: conditional P(Y > k | Y >= k) = 0.5 for every k -> P(Y > k) = 0.5^(k+1)
    p = class_logits(torch.zeros(1, 4), 'corn', K).exp()[0]
    expected = torch.tensor([0.5, 0.25, 0.125, 0.0625, 0.0625])
    assert torch.allclose(p, expected, atol=1e-6) and math.isclose(float(p.sum()), 1.0, rel_tol=1e-6)
    # a confident "not above grade 0" puts the mass on class 0
    assert int(class_logits(torch.tensor([[-9.0, 0.0, 0.0, 0.0]]), 'corn', K).argmax()) == 0
    assert int(class_logits(torch.full((1, 4), 9.0), 'corn', K).argmax()) == 4


def test_corn_logit_adjustment():
    counts = np.array([60, 20, 10, 6, 4])
    off = corn_logit_adjustment(counts, tau=1.0).numpy()
    # task k: P(Y > k | Y >= k) = sum(counts[k+1:]) / sum(counts[k:])
    exp = [math.log(40 / 60), math.log(20 / 20), math.log(10 / 10), math.log(4 / 6)]
    assert np.allclose(off, exp, atol=1e-6)
    assert np.allclose(corn_logit_adjustment(counts, tau=0.5).numpy(), 0.5 * np.array(exp), atol=1e-6)


def test_corn_loss_matches_manual():
    torch.manual_seed(0)
    logits, labels = torch.randn(6, 4), torch.tensor([0, 1, 2, 3, 4, 2])
    manual = []
    for k in range(4):
        m = labels >= k
        manual.append(F.binary_cross_entropy_with_logits(logits[m, k], (labels[m] > k).float()))
    assert torch.allclose(corn_loss(logits, labels), torch.stack(manual).mean())
    off = torch.tensor([0.1, -0.2, 0.3, 0.0])
    assert torch.allclose(corn_loss(logits, labels, off), corn_loss(logits + off, labels))
    w = torch.ones(6)
    assert torch.allclose(corn_loss(logits, labels, weights=w), corn_loss(logits, labels))


def test_head_loss():
    torch.manual_seed(0)
    out, labels, w = torch.randn(4, 5), torch.tensor([0, 1, 3, 4]), torch.ones(4)
    off = torch.zeros(5)
    assert torch.equal(head_loss(out, labels, w, 'softmax', K, off), loss_fn(out, labels, off, w))
    hyb = torch.randn(4, 9)
    expected = loss_fn(hyb[:, :5], labels, off, w) + 0.5 * corn_loss(hyb[:, 5:], labels, None, w)
    assert torch.allclose(head_loss(hyb, labels, w, 'softmax_corn', K, off, None, 0.5), expected)


def test_class_weights_and_sampler_weights():
    counts = np.array([60, 20, 10, 6, 4])
    w = class_weight_vector(counts, 'inv_freq').numpy()
    raw = 100 / (5 * counts)
    assert np.allclose(w, raw / raw.mean()) and math.isclose(float(w.mean()), 1.0, rel_tol=1e-6)
    # weighted mean of the per-sample loss == F.cross_entropy(weight=...)
    torch.manual_seed(0)
    logits, labels = torch.randn(8, 5), torch.tensor([0, 0, 1, 2, 3, 4, 0, 1])
    cw = torch.from_numpy(w)
    assert torch.allclose(loss_fn(logits, labels, None, cw[labels]), F.cross_entropy(logits, labels, weight=cw))
    sw = balanced_sample_weights(np.array([0, 0, 0, 1, 2]), K)
    assert np.allclose(sw, [1 / 3, 1 / 3, 1 / 3, 1.0, 1.0])


def test_balanced_loader_is_seeded_and_balanced():
    labels = np.array([0] * 90 + [1] * 10)
    ds = torch.utils.data.TensorDataset(torch.arange(100))
    sw = balanced_sample_weights(labels, 2)

    def draws(seed):
        loader = make_train_loader(ds, 50, seed, 0, seed_aug=False, sample_weights=sw)
        return torch.cat([b[0] for _ in range(4) for b in loader])  # 4 epochs from one loader

    a, b = draws(1), draws(1)
    assert torch.equal(a, b) and not torch.equal(a, draws(2))
    share_minority = float((a >= 90).float().mean())
    assert 0.4 < share_minority < 0.6  # ~0.5 instead of 0.1


@pytest.mark.parametrize(
    'extra',
    [
        ['train.head=corn'],
        ['train.head=softmax_corn'],
        ['train.logit_adjust_tau=0', 'train.class_weight=inv_freq'],
        ['train.logit_adjust_tau=0', 'train.sampler=balanced'],
    ],
)
def test_training_arms_end_to_end(synthetic_data, tmp_path, extra):
    from thesis_final.data.dataset import BEDataset, load_split, make_eval_loader

    cfg = compose([*synthetic_overrides(synthetic_data), *extra])
    run_train(cfg, tmp_path, log=lambda _: None)
    meta = json.loads((tmp_path / 's42' / 'train.json').read_text())
    assert meta['status'] == 'complete'
    model, _ = load_checkpoint(tmp_path / 's42' / 'model_best.pt', cfg.backbone, K, cfg.train.head)
    ds = BEDataset.from_config(cfg, load_split(cfg, 'val'), train=False)
    r = predict_logits(model, make_eval_loader(ds, 16, 0), 'cpu', cfg.train.head, K)
    assert r['logits'].shape == (len(ds), K) and np.isfinite(r['logits']).all()
    if cfg.train.head == 'corn':  # class logits are log-probabilities
        assert np.allclose(np.exp(r['logits']).sum(1), 1.0, atol=1e-5)
