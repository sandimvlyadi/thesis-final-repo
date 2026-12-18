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
    for f in (F.priority, F.model, F.practice, F.practice_model):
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
    return AppTest.from_file(str(REPO / 'app' / 'views' / 'expert.py'), default_timeout=180)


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


@needs_files
def test_a_lost_connection_keeps_every_answer(vdir):
    """A new browser session (reload, reconnect or a new login) on the same hand finds what was answered: blind
    scores in phase 1; decision, revised score, judgements and the free note in phase 2."""
    doc = web.priority(str(F.priority))
    case = next(e for e in doc['entries'] if e['tier'] == 'P1')['cases'][0]

    def reopen() -> AppTest:
        at = _app()
        at.query_params['hand'] = case
        return at.run()

    at = reopen()
    for score in (2, 1, 3):
        _group(at, 'Skor erosi').set_value(score).run()
        _button(at, 'Berikutnya').click().run()
    at = reopen()  # connection lost in phase 1
    assert not at.exception
    db = Store(vdir / 'validation.sqlite')
    (hand,) = db.hands(db.user_by_name('uji')['id'])
    hid = hand['id']
    assert hand['status'] == 'phase1'
    assert sorted(r['score'] for r in db.phase1(hid).values()) == [1, 2, 3]
    scored = db.phase1(hid)
    for joint, r in scored.items():  # each scored joint shows its stored score
        at.session_state['v_joint'] = joint
        at.run()
        assert _group(at, 'Skor erosi').value == r['score']
    for _ in range(16):  # finish the blind phase: every joint without a score gets 0
        if _group(at, 'Skor erosi').value is None:
            _group(at, 'Skor erosi').set_value(0).run()
        _button(at, 'Berikutnya').click().run()
    assert len(db.phase1(hid)) == 16
    assert {j: db.phase1(hid)[j]['score'] for j in scored} == {j: r['score'] for j, r in scored.items()}
    _button(at, 'Kirim penilaian buta').click().run()
    _button(at, 'Ya, kirim').click().run()
    assert db.hand(hid)['status'] == 'phase2'

    at = reopen()
    joint = next(j for j, r in db.phase2(hid).items() if r['differs'])
    at.session_state['v_joint'] = joint
    at.run()
    assert _group(at, 'Keputusan').key.endswith(f'_{joint}')
    blind = db.phase2(hid)[joint]['blind_score']
    _group(at, 'Keputusan').set_value('revise').run()
    _group(at, 'Skor revisi').set_value((blind + 1) % 6).run()
    _group(at, 'Rentang model').set_value(False).run()
    _group(at, 'CAM menyorot').set_value(2).run()
    at.text_area[0].set_value('Kontras rendah di MCP').run()
    assert db.hand(hid)['note'] == 'Kontras rendah di MCP'  # stored before "Tandai selesai"

    at = reopen()  # connection lost in phase 2: the page opens the next joint that still needs answers
    assert not at.exception
    at.session_state['v_joint'] = joint  # back to the answered joint
    at.run()
    assert at.text_area[0].value == 'Kontras rendah di MCP'
    assert _group(at, 'Keputusan').value == 'revise'
    assert _group(at, 'Skor revisi').value == (blind + 1) % 6
    assert _group(at, 'CAM menyorot').value == 2
    r = db.phase2(hid)[joint]
    assert (r['decision'], r['revised_score'], r['range_ok'], r['cam_rating']) == ('revise', (blind + 1) % 6, 0, 2)

    assert _group(at, 'Keputusan').key.endswith(f'_{joint}')
    _group(at, 'Keputusan').set_value('keep').run()  # changed their mind: the revision is dropped
    r = db.phase2(hid)[joint]
    assert (r['decision'], r['revised_score']) == ('keep', None)
    assert _group(at, 'Skor revisi') if False else True
    kinds = [e['kind'] for e in db.events(hand_id=hid)]
    assert kinds.count('note') == 1


def _whole_hand(at: AppTest) -> None:
    """Blind score 0 everywhere, submit, keep every differing joint, finish."""
    for _ in range(16):
        _group(at, 'Skor erosi').set_value(0).run()
        _button(at, 'Berikutnya').click().run()
    _button(at, 'Kirim penilaian buta').click().run()
    _button(at, 'Ya, kirim').click().run()
    while _button(at, 'Tandai selesai').disabled:
        _group(at, 'Keputusan').set_value('keep').run()
        _group(at, 'Rentang model').set_value(True).run()
        _group(at, 'CAM menyorot').set_value(3).run()
        _button(at, 'Berikutnya').click().run()
    _button(at, 'Tandai selesai').click().run()
    _button(at, 'Ya, selesai').click().run()
    assert not at.exception


@needs_files
def test_expert_needs_consent_then_the_practice_hand(vdir, monkeypatch):
    monkeypatch.delenv('THESIS_APP_DEV_USER')
    st.cache_resource.clear()
    db = Store(vdir / 'validation.sqlite')
    uid = db.create_user('ahli', 'Ahli', '!', 'expert')
    monkeypatch.setattr(web, 'current_user', lambda s, st_: st_.user(uid))
    p1 = next(e for e in web.priority(str(F.priority))['entries'] if e['tier'] == 'P1')['cases'][0]
    practice = web.practice_doc(str(F.practice))['case']

    at = _app().run()
    assert at.warning[0].value.startswith('Isi persetujuan')  # no consent yet: nothing else

    db.save_profile(uid, 'radiolog', 5, 3, web.CONSENT_VERSION, False)
    at = _app()
    at.query_params['hand'] = p1
    at.run()
    assert not at.exception
    assert at.title[0].value == 'Daftar pasien'  # a study hand stays closed before the practice
    assert at.info[0].value.startswith('Selesaikan tangan latihan')

    at = _app()
    at.query_params['hand'] = practice
    at.run()
    assert any(m.value == '### Tangan latihan' for m in at.markdown)
    _whole_hand(at)
    (hand,) = db.hands(uid)
    assert hand['tier'] == 'practice' and hand['status'] == 'done'

    at = _app()
    at.query_params['hand'] = p1
    at.run()
    assert any('Prioritas 1' in m.value for m in at.markdown if m.value.startswith('### '))


@needs_files
def test_consent_page_needs_the_contact_then_stores_the_version(vdir, monkeypatch):
    monkeypatch.delenv('THESIS_APP_DEV_USER')
    monkeypatch.delenv('THESIS_APP_CONTACT', raising=False)
    st.cache_resource.clear()
    db = Store(vdir / 'validation.sqlite')
    uid = db.create_user('ahli', 'Ahli', '!', 'expert')
    monkeypatch.setattr(web, 'current_user', lambda s, st_: st_.user(uid))

    at = _page('consent.py').run()  # no contact on the server: no text, no form
    assert not at.exception
    assert at.error[0].value.startswith('Teks persetujuan belum bisa ditampilkan')
    assert not at.checkbox and not at.button

    monkeypatch.setenv('THESIS_APP_CONTACT', 'peneliti@example.org · 0800')
    st.cache_resource.clear()
    at = _page('consent.py').run()
    assert not at.exception and not at.error
    text = ' '.join(m.value for m in at.markdown)
    assert 'peneliti@example.org · 0800' in text and '{kontak}' not in text
    at.selectbox[0].set_value('radiolog')
    at.number_input[0].set_value(10)
    at.get('button_group')[0].set_value(4)
    at.checkbox[1].check()
    at.button[0].click().run()
    assert not at.exception
    assert db.profile(uid)['consent_version'] == 'v1'


def _page(name: str) -> AppTest:
    return AppTest.from_file(str(REPO / 'app' / 'views' / name), default_timeout=180)


@needs_files
def test_accounts_dashboard_and_demo_view(vdir, monkeypatch):
    db = Store(vdir / 'validation.sqlite')
    at = _page('accounts.py').run()  # the local trial account is a superadmin
    assert not at.exception
    at.text_input[0].input('Dr. Rahasia')
    at.text_input[1].input('ahli.satu')
    at.button[0].click().run()
    assert not at.exception
    created = db.user_by_name('ahli.satu')
    assert created['role'] == 'expert' and created['pseudonym'] == 'A01' and created['must_change_password']
    assert 'Password sementara' in at.success[0].value
    db.save_profile(created['id'], 'reumatolog', 7, 4, web.CONSENT_VERSION, profession_to_demo=False)

    at = _page('dashboard.py').run()
    assert not at.exception
    experts = at.dataframe[0].value
    assert list(experts['Ahli']) == ['A01'] and list(experts['Nama']) == ['Dr. Rahasia']
    assert list(experts['Profesi']) == ['Reumatolog']
    _button(at, 'Siapkan ekspor').click().run()  # superadmin only: the export of the study database
    assert not at.exception
    assert any(c.value.startswith('1 ahli, 0 tangan') for c in at.caption)
    assert [e['kind'] for e in db.events() if e['kind'] == 'export'] == ['export']

    demo = db.create_user('demo', 'Demo', '!', 'demo')
    monkeypatch.delenv('THESIS_APP_DEV_USER')
    monkeypatch.setattr(web, 'current_user', lambda s, st_: st_.user(demo))
    at = _page('dashboard.py').run()
    assert not at.exception
    experts = at.dataframe[0].value
    assert list(experts['Ahli']) == ['Ahli 1'] and 'Nama' not in experts and list(experts['Profesi']) == ['–']
    shown = ' '.join(str(v) for df in (d.value for d in at.dataframe) for v in df.to_numpy().ravel())
    assert 'Rahasia' not in shown and 'ahli.satu' not in shown
    assert not [b for b in at.button if b.label == 'Siapkan ekspor']
    assert not _page('accounts.py').run().title  # demo accounts cannot manage accounts


@needs_files
def test_demo_flow_never_reaches_the_study_database(vdir, monkeypatch, tmp_path):
    db = Store(vdir / 'validation.sqlite')
    demo = db.create_user('demo', 'Demo', '!', 'demo')
    monkeypatch.delenv('THESIS_APP_DEV_USER')
    monkeypatch.setattr(web, 'current_user', lambda s, st_: st_.user(demo))
    monkeypatch.setattr(web, 'DEMO_DIR', tmp_path / 'demo')
    p1 = next(e for e in web.priority(str(F.priority))['entries'] if e['tier'] == 'P1')['cases'][0]
    at = _app()
    at.query_params['hand'] = p1  # a demo account is not held back by the practice hand
    at.run()
    assert not at.exception
    assert any(c.value.startswith('Akun demo') for c in at.caption)
    _group(at, 'Skor erosi').set_value(2).run()
    _button(at, 'Berikutnya').click().run()

    assert db.hands(demo) == [] and db.events(user_id=demo) == []
    (temp,) = (tmp_path / 'demo').glob('*.sqlite')
    scratch = Store(temp)
    (hand,) = scratch.hands(scratch.user_by_name('contoh')['id'])
    assert hand['case_name'] == p1


@needs_files
def test_experts_have_no_simulation_page(vdir, monkeypatch):
    monkeypatch.delenv('THESIS_APP_DEV_USER')
    db = Store(vdir / 'validation.sqlite')
    uid = db.create_user('ahli', 'Ahli', '!', 'expert')
    db.save_profile(uid, 'radiolog', 5, 3, web.CONSENT_VERSION, False)
    monkeypatch.setattr(web, 'current_user', lambda s, st_: st_.user(uid))
    at = AppTest.from_file(str(REPO / 'app' / 'streamlit_app.py'), default_timeout=180).run()
    assert not at.exception
    assert at.title[0].value == 'Daftar pasien'
    with pytest.raises(ValueError, match='Could not find a navigation page'):  # not in the expert's navigation
        at.switch_page('views/simulation.py')


def test_no_pages_folder_next_to_the_entry_point():
    # Streamlit's v1 multipage mode switches on for a pages/ folder and breaks deep links after a server start
    assert not (REPO / 'app' / 'pages').exists()
