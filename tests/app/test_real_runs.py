"""The app on the real dataset and the real run folders (skipped when either is absent).

- The step-by-step trace of a real checkpoint equals the model's own forward, and stays close to the logits the
  run stored on its training GPU (TF32 there, fp32 on CPU here).
- The whole page renders without an exception for the default selection, for the validation split and with the
  selected position on the edges of the input.
- Step 10 recomputes how calibration chose T, and gets the stored T and tune NLL back.
- Step 11 recomputes every conformal threshold from the calibration joints, and gets the stored ones back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('streamlit')

from settings import load_settings
from sim.catalog import discover_runs, load_split

REPO = Path(__file__).resolve().parents[2]
S = load_settings()
HAVE_DATA = (S.be_root / 'test' / '_annotation_be_scores.json').is_file()
RUNS = discover_runs(S.runs_root) if S.runs_root.is_dir() else []
WEIGHTS = sorted({r.weights_run for r in RUNS if r.has_weights})
needs_real = pytest.mark.skipif(not (HAVE_DATA and WEIGHTS), reason='needs the RAM-H1200 dataset and run folders')

MAX_GPU_DIFF = 0.1  # |stored - CPU| per logit; observed at most 0.05 over all runs and seeds


@needs_real
@pytest.mark.parametrize('weights_run', WEIGHTS, ids=lambda p: p.name)
def test_trace_of_a_real_checkpoint(weights_run):
    import torch

    from sim.forward import checkpoint_path, load_model, run_trace
    from sim.official import find, load_logits
    from sim.recipe import load_recipe
    from thesis_final.data.transforms import read_roi, to_tensor

    rec = load_recipe(weights_run)
    model = load_model(checkpoint_path(weights_run, 42), rec.cfg.backbone, len(S.classes))
    stored = load_logits(weights_run, 42, 'test')
    for i in np.random.default_rng(0).choice(len(stored['case']), 3, replace=False):
        case, joint = str(stored['case'][i]), str(stored['joint'][i])
        assert find(stored, case, joint) == i
        roi = S.be_root / 'test' / case / f'{joint}.bmp'
        img = read_roi(str(roi), rec.input_size, rec.resize_mode, rec.resize_impl)
        x = to_tensor(img, rec.in_channels, rec.normalize).numpy()
        tr = run_trace(model, x)
        with torch.no_grad():
            ref = model(torch.from_numpy(x)[None])[0].numpy()
        np.testing.assert_allclose(tr.logits, ref, rtol=0, atol=1e-4)
        assert np.abs(tr.logits - stored['logits'][i]).max() < MAX_GPU_DIFF


@pytest.mark.skipif(not RUNS, reason='needs run folders')
@pytest.mark.parametrize('run', RUNS, ids=lambda r: r.path.name)
def test_temperature_search_reproduces_calibration(run):
    import json

    from sim.official import t_search

    if not run.weights_run:
        pytest.skip('no weights run')
    for seed in run.seeds:
        c = json.loads((run.path / f's{seed}' / 'calibration.json').read_text())
        res = t_search(run.weights_run, seed, c['t_grid'], c['T'])
        if res is None:
            pytest.skip('no validation logits')
        assert min(res.rows, key=lambda r: r.nll).t == c['T']
        assert res.loss_sum / res.n_tune == pytest.approx(c['tune_nll'], abs=1e-9)
        assert (res.n_tune, res.n_cal) == (c['n_tune'], c['n_cal'])
        nll1 = next(r.nll for r in res.rows if abs(r.t - 1.0) < 1e-9)
        assert res.right.n + res.wrong.n == res.n_tune
        assert (res.right.loss1 + res.wrong.loss1) / res.n_tune == pytest.approx(nll1, abs=1e-9)
        assert res.right.loss_t > res.right.loss1 and res.wrong.loss_t < res.wrong.loss1  # T > 1 on every run


@pytest.mark.skipif(not RUNS, reason='needs run folders')
@pytest.mark.parametrize('run', RUNS, ids=lambda r: r.path.name)
def test_thresholds_reproduce_calibration(run):
    from sim.official import cal_scores, load_calibration

    if not run.weights_run:
        pytest.skip('no weights run')
    for seed in run.seeds:
        cal = load_calibration(run.path, seed, list(S.classes))
        cs = cal_scores(run.weights_run, seed, cal.T, cal.alpha)
        if cs is None:
            pytest.skip('no validation logits')
        assert len(cs.scores) == sum(cal.n_cal)
        for c, src in enumerate(cal.q_source):
            members = [c] if src == 'class' else next(g for g in cal.groups if c in g) if src == 'group' else None
            assert cs.q(members if members is not None else list(range(len(S.classes)))) == cal.q[c]


@pytest.fixture(autouse=True)
def _local_account(tmp_path, monkeypatch):
    """The app needs a login; the local trial account without study files opens the simulation alone."""
    monkeypatch.setenv('THESIS_APP_DEV_USER', 'uji')
    monkeypatch.setenv('THESIS_APP_VALIDATION_DIR', str(tmp_path))
    import ui

    ui.settings.clear()
    yield
    ui.settings.clear()


def _page(selection: dict, pos: tuple[int, int] | None = None):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO / 'app' / 'streamlit_app.py'), default_timeout=300)
    for k, v in selection.items():
        at.session_state[k] = v
    if pos is not None:
        at.session_state['pos'] = pos
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    for k, v in selection.items():
        assert at.session_state[k] == v
    return at


@needs_real
def test_page_renders_the_default_selection():
    at = _page({})
    assert at.title[0].value
    assert at.session_state['sel_run'] in {r.name for r in RUNS}


@needs_real
def test_page_renders_validation_edges_and_another_run():
    final = next(r for r in RUNS if r.has_weights)
    pid, pat = next(iter(load_split(S.be_root, 'val', list(S.joints)).items()))
    vid, vis = next(iter(pat.visits.items()))
    side, hand = next(iter(vis.hands.items()))
    joints = list(hand.joints)
    base = {'sel_run': final.name, 'sel_seed': final.seeds[-1], 'sel_split': 'val', 'sel_patient': pid,
            'sel_visit': vid, 'sel_side': side}  # fmt: skip
    _page(base | {'sel_joint': joints[0]}, pos=(0, 0))
    _page(base | {'sel_joint': joints[-1]}, pos=(223, 223))
    reuse = next((r for r in RUNS if r.reuses_weights), None)
    if reuse is not None:  # a recalibration run: another run's weights and logits, its own calibration
        _page({'sel_run': reuse.name, 'sel_seed': reuse.seeds[0]})
