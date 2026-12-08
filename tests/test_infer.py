"""Stage 4: inference from checkpoints of a training run (synthetic data)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from thesis_final.config import compose
from thesis_final.data.dataset import BEDataset, load_split
from thesis_final.infer.core import find_checkpoint, infer_seed, load_checkpoint, run_infer
from thesis_final.logits import LogitsError, load_logits
from thesis_final.train.core import run_train

from conftest import synthetic_overrides


@pytest.fixture(scope='module')
def trained(synthetic_data, tmp_path_factory):
    cfg = compose(synthetic_overrides(synthetic_data))
    run = tmp_path_factory.mktemp('train')
    run_train(cfg, run, log=lambda _: None)
    return cfg, run


def test_infer_cfg_validation():
    assert compose(['profile=local']).infer.batch_size == 32
    with pytest.raises(Exception, match='infer.batch_size'):
        compose(['profile=local', 'infer.batch_size=0'])


def test_find_checkpoint(trained, tmp_path):
    _, run = trained
    assert find_checkpoint(run, 42) == run / 's42' / 'model_best.pt'
    with pytest.raises(LogitsError, match='seed 7'):
        find_checkpoint(run, 7)


def test_checkpoint_loads_strict(trained):
    cfg, run = trained
    model, meta = load_checkpoint(run / 's42' / 'model_best.pt', cfg.backbone, 5)
    assert meta['epoch'] == 0 and not model.training


def test_infer_outputs_and_skip(trained, tmp_path):
    cfg, run = trained
    info = run_infer(cfg, run, tmp_path, log=lambda *_: None)['s42']
    assert info['checkpoint_epoch'] == 0 and info['splits']['val']['n'] == 64
    records = load_split(cfg, 'val')
    val = load_logits(tmp_path / 's42' / 'val_logits.npz')
    assert val.case == [r['case'] for r in records] and val.joint == [r['joint'] for r in records]
    assert np.isfinite(np.asarray(val.logits)).all()
    with np.load(tmp_path / 's42' / 'val_logits.npz') as z:  # pred = SvdH grade of the argmax
        assert (z['pred'] == np.array([0, 1, 2, 3, 5])[z['logits'].argmax(1)]).all()

    ds = {s: BEDataset.from_config(cfg, load_split(cfg, s), train=False) for s in ('val', 'test')}
    mtime = (tmp_path / 's42' / 'val_logits.npz').stat().st_mtime_ns
    again = infer_seed(cfg, run / 's42' / 'model_best.pt', tmp_path / 's42', ds, log=lambda *_: None)
    assert again == json.loads((tmp_path / 's42' / 'infer.json').read_text())
    assert (tmp_path / 's42' / 'val_logits.npz').stat().st_mtime_ns == mtime  # skipped, not recomputed
