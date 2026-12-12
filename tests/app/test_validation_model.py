"""The model-output file experts see: round trip, no labels, and (when present) the real file against the run."""

from __future__ import annotations

import json

import numpy as np
import pytest

from settings import load_settings
from validation.model_outputs import ModelOutputs

CLASSES = (0, 1, 2, 3, 5)


def _outputs(n: int = 3) -> ModelOutputs:
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(5), size=n)
    return ModelOutputs(
        case=np.array([f'C{i}' for i in range(n)]),
        joint=np.array(['R'] * n),
        classes=CLASSES,
        grade=np.array([CLASSES[i] for i in probs.argmax(1)]),
        probs=probs,
        in_set=np.array([[True, False, True, False, False]] * n),
        lo=np.zeros(n, dtype=np.int64),
        hi=np.array([0, 2, 5]),
        cam=rng.normal(size=(n, 5, 7, 7)).astype(np.float32),
        meta={'run': 'x', 'seed': 42},
    )


def test_round_trip_and_snapshot(tmp_path):
    mo = _outputs()
    mo.save(tmp_path / 'm.npz')
    back = ModelOutputs.load(tmp_path / 'm.npz')
    assert back.meta == mo.meta and np.array_equal(back.cam, mo.cam)
    s = back.snapshot('C2', 'R')
    assert (s.range_lo, s.range_hi, s.flag, s.model_set) == (0, 5, 'yellow', (0, 2))
    assert back.snapshot('C0', 'R').flag == 'blue'
    assert set(s.probs) == set(CLASSES)
    with pytest.raises(KeyError):
        back.snapshot('C9', 'R')


def test_file_with_labels_is_refused(tmp_path):
    mo = _outputs()
    mo.save(tmp_path / 'm.npz')
    with np.load(tmp_path / 'm.npz') as z:
        data = {k: z[k] for k in z.files}
    np.savez(tmp_path / 'bad.npz', **data, labels=np.zeros(3))
    with pytest.raises(ValueError, match='labels'):
        ModelOutputs.load(tmp_path / 'bad.npz')


S = load_settings()
REAL = sorted(S.validation_dir.glob('model_*_s*.npz')) if S.validation_dir.is_dir() else []


@pytest.mark.skipif(not REAL, reason='needs runs/validation/model_*.npz (scripts/make_model_outputs.py)')
@pytest.mark.parametrize('path', REAL, ids=lambda p: p.name)
def test_real_file_matches_its_run(path):
    import pandas as pd

    mo = ModelOutputs.load(path)
    meta = mo.meta
    with np.load(path) as z:
        assert not {'labels', 'gt', 'true_grade', 'label'} & set(z.files)
    if meta['split'] != 'test':  # the practice hand: compare with the official outputs of the stored logits
        from sim.catalog import discover_runs
        from validation.model_outputs import official_outputs

        info = next(r for r in discover_runs(S.runs_root) if r.name == meta['run'])
        off = official_outputs(info.path, info.weights_run, meta['seed'], meta['split'], list(S.classes))
        keep = np.isin(off['case'], meta['cases'])
        assert np.array_equal(off['case'][keep], mo.case) and np.array_equal(off['joint'][keep], mo.joint)
        assert np.array_equal(off['grade'][keep], mo.grade) and np.allclose(off['probs'][keep], mo.probs)
        assert np.array_equal(off['lo'][keep], mo.lo) and np.array_equal(off['hi'][keep], mo.hi)
        assert mo.cam.shape == (len(mo.case), len(mo.classes), 7, 7)
        return
    pred = pd.read_csv(S.runs_root / meta['run'] / f's{meta["seed"]}' / 'predictions.csv')
    assert len(pred) == len(mo.case)
    for r in pred.sample(200, random_state=0).itertuples():
        s = mo.snapshot(r.case, r.joint)
        assert (s.grade, s.range_lo, s.range_hi) == (r.pred_grade, r.set_lo, r.set_hi)
        assert s.probs[5] == pytest.approx(r.p_5, abs=1e-9)
    assert float(np.mean(mo.lo == mo.hi)) == pytest.approx(0.159, abs=0.01) or meta['run'] != (
        '261210212642_done_rtx_final'
    )
    assert json.dumps(meta)  # plain JSON
    assert mo.cam.shape == (len(mo.case), len(mo.classes), 7, 7)
