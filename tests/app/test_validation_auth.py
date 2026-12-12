"""Login, lockout, sessions and password changes, on a temporary database with a fake clock."""

from __future__ import annotations

import sqlite3

import pytest

pytest.importorskip('bcrypt')  # the app extra; CI runs without it

from validation import auth
from validation.store import Store


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def env(tmp_path):
    clock = Clock()
    db = Store(tmp_path / 'v.sqlite', clock=clock)
    uid = db.create_user('ahli', 'Ahli', auth.hash_password('rahasia1'), 'expert', must_change_password=True)
    return db, uid, clock


def test_login_opens_a_session_and_logout_ends_it(env):
    db, uid, _ = env
    token = auth.login(db, ' ahli ', 'rahasia1')
    assert auth.session_user(db, token)['id'] == uid
    assert db.user(uid)['last_login_at'] == 1000.0
    auth.logout(db, token)
    assert auth.session_user(db, token) is None
    assert [e['kind'] for e in db.events(user_id=uid)] == ['login', 'logout']


def test_only_the_hash_of_the_token_is_stored(env, tmp_path):
    db, _, _ = env
    token = auth.login(db, 'ahli', 'rahasia1')
    assert token.encode() not in (tmp_path / 'v.sqlite').read_bytes()


@pytest.mark.parametrize('name, password', [('ahli', 'salah'), ('orang', 'rahasia1'), ('ahli', '')])
def test_bad_logins(env, name, password):
    db, _, _ = env
    with pytest.raises(auth.LoginFailed) as e:
        auth.login(db, name, password)
    assert e.value.reason == 'bad'


def test_five_failures_lock_for_fifteen_minutes(env):
    db, uid, clock = env
    for _ in range(auth.MAX_FAILS):
        with pytest.raises(auth.LoginFailed):
            auth.login(db, 'ahli', 'salah')
    with pytest.raises(auth.LoginFailed) as e:
        auth.login(db, 'ahli', 'rahasia1')  # even the right password
    assert e.value.reason == 'locked'
    clock.t += auth.LOCK_S + 1
    assert auth.login(db, 'ahli', 'rahasia1')
    assert db.user(uid)['failed_logins'] == 0


def test_sessions_end_when_idle_or_old(env):
    db, _, clock = env
    token = auth.login(db, 'ahli', 'rahasia1')
    clock.t += auth.IDLE_S - 1
    assert auth.session_user(db, token) is not None  # and refreshed
    clock.t += auth.IDLE_S + 1
    assert auth.session_user(db, token) is None
    token = auth.login(db, 'ahli', 'rahasia1')
    for _ in range(auth.TTL_S // (auth.IDLE_S // 2) + 1):
        clock.t += auth.IDLE_S // 2
        last = auth.session_user(db, token)
    assert last is None


def test_password_change_keeps_only_the_current_session(env):
    db, uid, _ = env
    here = auth.login(db, 'ahli', 'rahasia1')
    elsewhere = auth.login(db, 'ahli', 'rahasia1')
    db.set_password_hash(uid, auth.hash_password('baru123'), keep_token_hash=auth.token_hash(here))
    assert auth.session_user(db, here) is not None and auth.session_user(db, elsewhere) is None
    assert not db.user(uid)['must_change_password']
    with pytest.raises(auth.LoginFailed):
        auth.login(db, 'ahli', 'rahasia1')
    assert auth.login(db, 'ahli', 'baru123')


def test_deactivated_account_cannot_log_in(env):
    db, uid, _ = env
    token = auth.login(db, 'ahli', 'rahasia1')
    db.set_active(uid, False)
    assert auth.session_user(db, token) is None
    with pytest.raises(auth.LoginFailed):
        auth.login(db, 'ahli', 'rahasia1')


def test_account_without_password_cannot_log_in(tmp_path):
    db = Store(tmp_path / 'v.sqlite')
    db.create_user('dev', 'Dev', '!', 'superadmin')
    with pytest.raises(auth.LoginFailed):
        auth.login(db, 'dev', '!')


def test_version_one_database_is_migrated(tmp_path):
    path = tmp_path / 'old.sqlite'
    Store(path).create_user('x', 'X', '!', 'expert')
    db = sqlite3.connect(path)  # back to the version-1 users table
    for col in ('must_change_password', 'failed_logins', 'locked_until', 'last_login_at'):
        db.execute(f'ALTER TABLE users DROP COLUMN {col}')
    db.execute('PRAGMA user_version = 1')
    db.commit()
    db.close()
    user = Store(path).user_by_name('x')
    assert user['must_change_password'] == 0 and user['failed_logins'] == 0 and user['locked_until'] is None
    assert sqlite3.connect(path).execute('PRAGMA user_version').fetchone()[0] == 2
