"""Activity signals: the token, the hand-and-phase check, and what ends up in the event log."""

from __future__ import annotations

import json

import pytest

from validation.activity import Rejected, grant, record, resolve
from validation.store import ModelSnapshot, Store


@pytest.fixture
def setup(tmp_path):
    db = Store(tmp_path / 'v.sqlite')
    a = db.create_user('a', 'A', 'h', 'expert')
    b = db.create_user('b', 'B', 'h', 'expert')
    ctx = db.context_id('0.1', 'c', 'run', 42, 'w', 'd')
    hid = db.start_hand(a, 'CASE_L', 'P', 'V', 'L', 'P1', ctx)
    return db, a, b, hid


def _body(token, **kw):
    return json.dumps({'token': token, 'kind': 'heartbeat', 'hand_id': 1, 'phase': 1, 'joint': 'IP'} | kw).encode()


def test_signal_is_logged_with_session_and_client_time(setup):
    db, a, _, hid = setup
    tok = grant(a, 'sess-1')
    record(db, _body(tok, hand_id=hid, client_ts=123.5))
    record(db, _body(tok, hand_id=hid, kind='hidden', joint=None))
    ev = db.events(hand_id=hid)[-2:]
    assert [e['kind'] for e in ev] == ['heartbeat', 'hidden']
    assert ev[0]['session'] == 'sess-1' and ev[0]['client_ts'] == 123.5 and ev[0]['joint'] == 'IP'
    assert ev[0]['user_id'] == a and ev[0]['phase'] == 1


@pytest.mark.parametrize(
    'change',
    [
        {'token': 'nope'},
        {'kind': 'score'},  # answers go through the page, never through this endpoint
        {'phase': 2},  # the hand is still in phase 1
        {'hand_id': 999},
        {'hand_id': '1'},
    ],
)
def test_rejected_signals_write_nothing(setup, change):
    db, a, _, hid = setup
    tok = grant(a, 's')
    body = json.loads(_body(tok, hand_id=hid)) | change
    before = len(db.events())
    with pytest.raises(Rejected):
        record(db, json.dumps(body).encode())
    assert len(db.events()) == before


def test_other_users_hand_is_rejected(setup):
    db, _, b, hid = setup
    with pytest.raises(Rejected):
        record(db, _body(grant(b, 's'), hand_id=hid))


def test_bad_bodies(setup):
    db = setup[0]
    for raw in (b'not json', b'[1, 2]', b'x' * 5000):
        with pytest.raises(Rejected):
            record(db, raw)


def test_phase_two_after_submit(setup):
    db, a, _, hid = setup
    db.set_phase1(hid, 'IP', 1)
    db.submit_phase1(hid, ['IP'], {'IP': ModelSnapshot(1, {0: 0.2, 1: 0.8}, 1, 1, (1,))})
    tok = grant(a, 's')
    with pytest.raises(Rejected):
        record(db, _body(tok, hand_id=hid, phase=1))
    record(db, _body(tok, hand_id=hid, phase=2))
    assert db.events(hand_id=hid)[-1]['phase'] == 2


def test_tokens_expire():
    tok = grant(1, 's', now=0.0)
    assert resolve(tok, now=10.0) is not None
    assert resolve(tok, now=10 * 24 * 3600.0) is None
