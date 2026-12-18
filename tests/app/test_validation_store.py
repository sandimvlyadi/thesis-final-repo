"""Validation storage: the locking rules of the two phases, the model snapshot, events and login sessions."""

from __future__ import annotations

import sqlite3
from itertools import pairwise

import pytest

from validation.store import ModelSnapshot, Store, StoreError

JOINTS = ['A', 'B', 'C']


class Clock:
    def __init__(self) -> None:
        self.t = 1_000.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


@pytest.fixture
def store(tmp_path) -> Store:
    return Store(tmp_path / 'v.sqlite', clock=Clock())


def _snap(grade: int, lo: int, hi: int) -> ModelSnapshot:
    return ModelSnapshot(grade, {0: 0.5, 1: 0.2, 2: 0.1, 3: 0.1, 5: 0.1}, lo, hi, tuple(range(lo, hi + 1)))


SNAPS = {'A': _snap(0, 0, 0), 'B': _snap(1, 0, 2), 'C': _snap(2, 1, 3)}


@pytest.fixture
def hand(store):
    uid = store.create_user('ahli1', 'Ahli Satu', 'hash', 'expert')
    ctx = store.context_id('0.1', 'abc', 'run', 42, 'w' * 64, 'd' * 64)
    return uid, store.start_hand(uid, 'CASE_L', 'P1', 'V1', 'L', 'P1', ctx, session='s1')


def _score_all(store, hid):
    store.set_phase1(hid, 'A', 0, confidence='tinggi')
    store.set_phase1(hid, 'B', 2)
    store.set_phase1(hid, 'C', None, ungradable=True)


def test_users_get_pseudonyms_and_unique_names(store):
    a = store.create_user('a', 'A', 'h', 'expert')
    b = store.create_user('b', 'B', 'h', 'expert')
    s = store.create_user('admin', 'Admin', 'h', 'superadmin')
    assert [store.user(i)['pseudonym'] for i in (a, b, s)] == ['A01', 'A02', None]
    with pytest.raises(StoreError):
        store.create_user('a', 'A again', 'h', 'expert')
    with pytest.raises(StoreError):
        store.create_user('c', 'C', 'h', 'guest')


def test_context_is_reused(store):
    a = store.context_id('0.1', 'abc', 'run', 42, 'w', 'd')
    assert store.context_id('0.1', 'abc', 'run', 42, 'w', 'd') == a
    assert store.context_id('0.1', 'def', 'run', 42, 'w', 'd') != a


def test_start_hand_is_idempotent(store, hand):
    uid, hid = hand
    ctx = store.hand(hid)['context_id']
    assert store.start_hand(uid, 'CASE_L', 'P1', 'V1', 'L', 'P1', ctx) == hid
    assert [e['kind'] for e in store.events(hand_id=hid)] == ['open_hand', 'open_hand']


def test_phase1_needs_every_joint_then_locks(store, hand):
    _, hid = hand
    store.set_phase1(hid, 'A', 0)
    with pytest.raises(StoreError, match='B, C'):
        store.submit_phase1(hid, JOINTS, SNAPS)
    _score_all(store, hid)
    store.set_phase1(hid, 'A', 1)  # still editable before submitting
    with pytest.raises(StoreError):
        store.set_phase2(hid, 'A', 'keep')  # phase 2 not open yet
    store.submit_phase1(hid, JOINTS, SNAPS)
    assert store.hand(hid)['status'] == 'phase2'
    with pytest.raises(StoreError, match='phase2'):
        store.set_phase1(hid, 'A', 0)
    assert store.phase1(hid)['A']['score'] == 1


def test_bad_phase1_values(store, hand):
    _, hid = hand
    for kwargs in ({'score': 6}, {'score': 1, 'ungradable': True}, {'score': 1, 'confidence': 'pasti'}):
        with pytest.raises(StoreError):
            store.set_phase1(hid, 'A', **kwargs)


def test_snapshot_and_differs(store, hand):
    _, hid = hand
    _score_all(store, hid)
    store.submit_phase1(hid, JOINTS, SNAPS)
    p2 = store.phase2(hid)
    assert p2['A']['flag'] == 'blue' and p2['B']['flag'] == 'yellow'
    assert (p2['A']['differs'], p2['B']['differs'], p2['C']['differs']) == (0, 1, None)  # C not gradable
    assert p2['B']['model_probs'][5] == 0.1 and p2['C']['model_set'] == [1, 2, 3]
    assert p2['B']['blind_score'] == 2


def test_phase2_rules_and_finish(store, hand):
    _, hid = hand
    _score_all(store, hid)
    store.submit_phase1(hid, JOINTS, SNAPS)
    with pytest.raises(StoreError, match='B'):
        store.finish_hand(hid)  # B differs and has no decision
    with pytest.raises(StoreError):
        store.set_phase2(hid, 'B', 'revise')  # revise needs a score
    with pytest.raises(StoreError):
        store.set_phase2(hid, 'B', 'keep', revised_score=1)
    with pytest.raises(StoreError):
        store.set_phase2(hid, 'B', 'revise', revised_score=2)  # same as the blind score
    with pytest.raises(StoreError):
        store.set_phase2(hid, 'B', 'keep', cam_rating=6)
    store.set_phase2(hid, 'B', 'revise', revised_score=1)
    assert store.incomplete(hid) == ['B']  # range judgement and CAM rating still missing
    with pytest.raises(StoreError, match='B'):
        store.finish_hand(hid)
    store.set_phase2(hid, 'B', 'revise', revised_score=1, range_ok=True, cam_rating=4)
    assert store.incomplete(hid) == []
    store.set_phase2(hid, 'A', None, range_ok=False)  # optional review of a joint that agrees
    store.finish_hand(hid, note='kontras rendah')
    h = store.hand(hid)
    assert h['status'] == 'done' and h['note'] == 'kontras rendah'
    with pytest.raises(StoreError):
        store.set_phase2(hid, 'B', 'keep')
    p2 = store.phase2(hid)
    assert (p2['B']['revised_score'], p2['B']['range_ok'], p2['B']['cam_rating']) == (1, 1, 4)


def test_every_change_is_logged(store, hand):
    uid, hid = hand
    _score_all(store, hid)
    store.log(uid, 'open_joint', hid, 1, 'A', session='s1', client_ts=5.0)
    store.submit_phase1(hid, JOINTS, SNAPS)
    store.set_phase2(hid, 'B', 'keep', range_ok=False, cam_rating=2)
    store.finish_hand(hid)
    kinds = [e['kind'] for e in store.events(hand_id=hid)]
    assert kinds == ['open_hand', 'score', 'score', 'score', 'open_joint', 'submit_phase1', 'review', 'finish']
    ev = store.events(hand_id=hid)
    assert ev[1]['payload'] == {'score': 0, 'ungradable': False, 'confidence': 'tinggi'}
    assert ev[4]['client_ts'] == 5.0 and ev[4]['session'] == 's1'
    assert all(a['server_ts'] < b['server_ts'] for a, b in pairwise(ev))


def test_failed_change_writes_nothing(store, hand):
    _, hid = hand
    before = len(store.events(hand_id=hid))
    with pytest.raises(StoreError):
        store.submit_phase1(hid, JOINTS, SNAPS)
    assert len(store.events(hand_id=hid)) == before
    assert store.phase2(hid) == {}


def test_auth_sessions_expire_idle_and_revoke(store):
    clock = store.clock
    uid = store.create_user('a', 'A', 'h', 'expert')
    store.create_auth_session('tok', uid, ttl_s=100)
    assert store.auth_session('tok', idle_s=50)['user_id'] == uid
    clock.t += 60  # idle longer than 50 s
    assert store.auth_session('tok', idle_s=50) is None
    assert store.auth_session('tok', idle_s=1e9) is None  # revoked for good
    store.create_auth_session('tok2', uid, ttl_s=100)
    store.set_active(uid, False)
    assert store.auth_session('tok2', idle_s=1e9) is None
    assert store.auth_session('unknown', idle_s=1e9) is None


def test_schema_constraints_hold_without_the_api(store, hand):
    _, hid = hand
    db = sqlite3.connect(store.path)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO phase1_scores VALUES (?, 'X', 2, 1, NULL, 0)", (hid,))  # score and not gradable
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE hand_assessments SET status = 'lost' WHERE id = ?", (hid,))
    db.close()


def test_reopen_keeps_data(tmp_path):
    s1 = Store(tmp_path / 'v.sqlite')
    uid = s1.create_user('a', 'A', 'h', 'expert')
    s2 = Store(tmp_path / 'v.sqlite')
    assert s2.user(uid)['username'] == 'a'


def test_has_event_per_kind_and_phase(tmp_path):
    db = Store(tmp_path / 'v.sqlite')
    u = db.create_user('a', 'A', 'h', 'expert')
    assert not db.has_event(u, 'tour_end', 1)
    db.log(u, 'tour_end', None, 1)
    assert db.has_event(u, 'tour_end', 1) and db.has_event(u, 'tour_end')
    assert not db.has_event(u, 'tour_end', 2)


def test_note_is_stored_before_finish(store, hand):
    _, hid = hand
    with pytest.raises(StoreError, match='phase1'):
        store.set_note(hid, 'terlalu awal')  # no note in phase 1
    _score_all(store, hid)
    store.submit_phase1(hid, JOINTS, SNAPS)
    store.set_note(hid, '  kontras rendah  ')
    assert store.hand(hid)['note'] == 'kontras rendah'
    store.set_note(hid, 'kontras rendah')  # unchanged: no new event
    store.set_note(hid, '   ')  # blank clears it
    assert store.hand(hid)['note'] is None
    store.set_note(hid, 'tulang tumpang tindih')
    notes = [e for e in store.events(hand_id=hid) if e['kind'] == 'note']
    assert [e['payload'] for e in notes] == [{'chars': 14}, {'chars': 0}, {'chars': 21}]  # length only, no text
    store.set_phase2(hid, 'B', 'keep', range_ok=True, cam_rating=3)
    store.finish_hand(hid)  # without a note: the stored one is kept
    assert store.hand(hid)['note'] == 'tulang tumpang tindih'
    assert store.events(hand_id=hid)[-1]['payload'] == {'note': True}
    with pytest.raises(StoreError, match='done'):
        store.set_note(hid, 'setelah selesai')


def test_finish_with_a_note_replaces_the_stored_one(store, hand):
    _, hid = hand
    _score_all(store, hid)
    store.submit_phase1(hid, JOINTS, SNAPS)
    store.set_note(hid, 'lama')
    store.set_phase2(hid, 'B', 'keep', range_ok=True, cam_rating=3)
    store.finish_hand(hid, note='baru')
    assert store.hand(hid)['note'] == 'baru'
