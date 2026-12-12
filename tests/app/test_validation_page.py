"""The expert page end to end (AppTest): list of hands, blind scoring of one hand, and the lock after submitting.

Uses the real priority list and model-output file in a temporary validation folder with its own database, so the
real database is never touched. Skipped when those files or the dataset are absent.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip('streamlit')

import streamlit as st
from streamlit.testing.v1 import AppTest

from settings import load_settings
from validation import web
from validation.store import Store

REPO = Path(__file__).resolve().parents[2]
S = load_settings()
F = web.files(S)
HAVE = F.ready and (S.be_root / 'test' / '_annotation_be_scores.json').is_file()
needs_files = pytest.mark.skipif(not HAVE, reason='needs the dataset, priority_v1.json and the model-output file')


@pytest.fixture
def vdir(tmp_path, monkeypatch):
    for f in (F.priority, F.model):
        (tmp_path / f.name).symlink_to(f)
    monkeypatch.setenv('THESIS_APP_VALIDATION_DIR', str(tmp_path))
    monkeypatch.setenv('THESIS_APP_DEV_USER', 'uji')
    # AppTest leaves the page installed as __main__; DataLoader workers started later with "spawn" would import
    # it again and run the page. Put the real __main__ back afterwards.
    monkeypatch.setitem(sys.modules, '__main__', sys.modules['__main__'])
    st.cache_resource.clear()
    st.cache_data.clear()
    yield tmp_path
    st.cache_resource.clear()
    st.cache_data.clear()


def _app() -> AppTest:
    return AppTest.from_file(str(REPO / 'app' / 'pages' / 'expert.py'), default_timeout=180)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


@needs_files
def test_list_shows_priority_one_first(vdir):
    at = _app().run()
    assert not at.exception
    table = at.dataframe[0].value
    assert list(table['Prioritas'][:2]) == ['Prioritas 1', 'Prioritas 1']
    assert len(table) == 267
    assert [(m.label, m.value) for m in at.metric] == [
        ('Prioritas 1', '0 / 2'),
        ('Prioritas 2', '0 / 20'),
        ('Lainnya', '0 / 245'),
    ]


@needs_files
def test_blind_scoring_locks_after_submit(vdir):
    doc = web.priority(str(F.priority))
    case = next(e for e in doc['entries'] if e['tier'] == 'P1')['cases'][0]
    at = _app()
    at.query_params['hand'] = case
    at.run()
    assert not at.exception
    assert _button(at, 'Kirim penilaian buta').disabled
    for i in range(16):
        if i == 3:
            at.checkbox[0].check().run()  # one joint not gradable
        else:
            at.get('button_group')[0].set_value(i % 6).run()
        _button(at, 'Berikutnya').click().run()
        assert not at.exception
    _button(at, 'Kirim penilaian buta').click().run()
    _button(at, 'Ya, kirim').click().run()
    assert not at.exception
    assert any('Fase 2' in m.value for m in at.markdown)

    db = Store(vdir / 'validation.sqlite')
    (hand,) = db.hands(db.user_by_name('uji')['id'])
    assert hand['status'] == 'phase2' and hand['tier'] == 'P1' and hand['case_name'] == case
    p1 = db.phase1(hand['id'])
    assert len(p1) == 16 and sum(r['ungradable'] for r in p1.values()) == 1
    p2 = db.phase2(hand['id'])
    assert len(p2) == 16 and all(r['flag'] in ('blue', 'yellow') for r in p2.values())
    kinds = [e['kind'] for e in db.events(hand_id=hand['id']) if e['phase'] == 1]
    assert kinds[0] == 'open_hand' and kinds[-1] == 'submit_phase1' and kinds.count('open_joint') >= 16
    assert os.environ['THESIS_APP_VALIDATION_DIR'] == str(vdir)


def _group(at: AppTest, prefix: str):
    return next(g for g in at.get('button_group') if g.label.startswith(prefix))


@needs_files
def test_review_with_model_then_finish(vdir):
    doc = web.priority(str(F.priority))
    case = next(e for e in doc['entries'] if e['tier'] == 'P1')['cases'][0]
    at = _app()
    at.query_params['hand'] = case
    at.run()
    for _ in range(16):  # blind score 0 everywhere
        _group(at, 'Skor erosi').set_value(0).run()
        _button(at, 'Berikutnya').click().run()
    _button(at, 'Kirim penilaian buta').click().run()
    _button(at, 'Ya, kirim').click().run()

    db = Store(vdir / 'validation.sqlite')
    (hand,) = db.hands(db.user_by_name('uji')['id'])
    differs = [j for j, r in db.phase2(hand['id']).items() if r['differs']]
    assert differs, 'expected the model to disagree with all-zero scores somewhere'
    assert _button(at, 'Tandai selesai').disabled
    for n, _ in enumerate(differs):
        # the page opens the next joint that still needs answers
        _group(at, 'Keputusan').set_value('revise' if n == 0 else 'keep').run()
        if n == 0:
            _group(at, 'Skor revisi').set_value(1).run()
        _group(at, 'Rentang model').set_value(n % 2 == 0).run()
        _group(at, 'CAM menyorot').set_value(3).run()
        assert not at.exception
        _button(at, 'Berikutnya').click().run()
    assert db.incomplete(hand['id']) == []
    _button(at, 'Tandai selesai').click().run()
    _button(at, 'Ya, selesai').click().run()
    assert not at.exception
    assert db.hand(hand['id'])['status'] == 'done'
    kinds = [e['kind'] for e in db.events(hand_id=hand['id'])]
    assert kinds.count('tour_start') == 2  # the guide of each phase opens once for a new account
    reviews = db.phase2(hand['id'])
    assert sum(r['decision'] == 'revise' for r in reviews.values()) == 1
    assert at.success[0].value.startswith('Tangan ini sudah selesai')
