"""Accounts and login sessions (protocol: "Privasi, keamanan data dan lisensi").

Passwords are stored as bcrypt hashes. A login puts a random token in an HttpOnly cookie; the database keeps only
its SHA-256. A session ends after ``IDLE_S`` without a page action, after ``TTL_S`` in any case, on logout, on a
password change and when the account is deactivated. ``MAX_FAILS`` wrong passwords in a row lock the account for
``LOCK_S``.
"""

from __future__ import annotations

import hashlib
import secrets

import bcrypt

from validation.store import Store

COOKIE = 'svdh_session'
IDLE_S = 60 * 60
TTL_S = 12 * 60 * 60
MAX_FAILS = 5
LOCK_S = 15 * 60
MIN_PASSWORD = 6
_ALPHABET = 'abcdefghjkmnpqrstuvwxyz23456789'  # no look-alikes (i/l/1, o/0)


class LoginFailed(Exception):
    """``reason``: 'bad' (unknown user or wrong password) or 'locked'."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def check_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except ValueError:  # not a bcrypt hash, e.g. '!' for an account that cannot log in
        return False


def temporary_password(n: int = 10) -> str:
    return ''.join(secrets.choice(_ALPHABET) for _ in range(n))


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def login(store: Store, username: str, password: str) -> str:
    """Check the password and open a session; returns the cookie token."""
    user = store.user_by_name(username.strip())
    if user is None or not user['active']:
        check_password(password, _DUMMY)  # same work as for a real account
        raise LoginFailed('bad')
    if user['locked_until'] is not None and store.clock() < user['locked_until']:
        raise LoginFailed('locked')
    ok = check_password(password, user['password_hash'])
    store.login_result(user['id'], ok, MAX_FAILS, LOCK_S)
    if not ok:
        raise LoginFailed('bad')
    token = secrets.token_urlsafe(32)
    store.create_auth_session(token_hash(token), user['id'], TTL_S)
    return token


def session_user(store: Store, token: str | None) -> dict | None:
    """The user of a live session, or None."""
    if not token:
        return None
    s = store.auth_session(token_hash(token), IDLE_S)
    return None if s is None else store.user(s['user_id'])


def logout(store: Store, token: str | None) -> None:
    if token:
        store.revoke_auth_session(token_hash(token))


_DUMMY = hash_password(secrets.token_hex(8))
