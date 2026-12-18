"""SQLite storage of the expert validation (protocol: "Variabel yang dicatat").

Rules the store enforces, whatever the page does:

- Blind (phase 1) scores can change only while the hand is in phase 1. ``submit_phase1`` needs every joint scored
  (a grade or "not gradable"), locks them, and copies the model's outputs into ``phase2_reviews`` in the same
  transaction, so the review data stays complete even if the model file changes later.
- Phase 2 answers can change only while the hand is in phase 2. ``finish_hand`` needs a keep-or-revise decision,
  a range judgement and a CAM rating for every joint whose blind score differs from the model's grade.
- Every change also writes a row to ``events`` (append-only) in the same transaction; the timing analysis reads
  only ``events``.
- Dataset labels are never stored here.

Times are Unix seconds (float, UTC). One short-lived connection per call: Streamlit runs each session in its own
thread, and SQLite in WAL mode handles a few concurrent writers with ``busy_timeout``.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
ROLES = ('superadmin', 'expert', 'demo')
TIERS = ('P1', 'P2', 'other', 'practice')
CONFIDENCE = ('rendah', 'sedang', 'tinggi')
DECISIONS = ('keep', 'revise')
GRADES = (0, 1, 2, 3, 4, 5)  # the expert's scale; the model's classes are 0, 1, 2, 3, 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE,
    display_name  TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('superadmin', 'expert', 'demo')),
    pseudonym     TEXT UNIQUE,                 -- A01, A02, ... for experts; exports use only this
    active        INTEGER NOT NULL DEFAULT 1,
    created_at    REAL NOT NULL,
    must_change_password  INTEGER NOT NULL DEFAULT 0,   -- set for accounts made with a temporary password
    failed_logins         INTEGER NOT NULL DEFAULT 0,   -- consecutive failures since the last success
    locked_until          REAL,                         -- no login before this time
    last_login_at         REAL
);
CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash    TEXT PRIMARY KEY,            -- SHA-256 of the cookie token; the token itself is never stored
    user_id       INTEGER NOT NULL REFERENCES users(id),
    created_at    REAL NOT NULL,
    last_seen_at  REAL NOT NULL,
    expires_at    REAL NOT NULL,
    revoked       INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS expert_profiles (
    user_id             INTEGER PRIMARY KEY REFERENCES users(id),
    profession          TEXT NOT NULL,
    years_experience    REAL NOT NULL,
    svdh_familiarity    INTEGER NOT NULL CHECK (svdh_familiarity BETWEEN 1 AND 5),
    consent_at          REAL NOT NULL,
    consent_version     TEXT NOT NULL,
    profession_to_demo  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS contexts (
    id                INTEGER PRIMARY KEY,
    protocol_version  TEXT NOT NULL,
    app_commit        TEXT NOT NULL,
    model_run         TEXT NOT NULL,
    model_seed        INTEGER NOT NULL,
    weights_sha256    TEXT NOT NULL,
    priority_digest   TEXT NOT NULL,
    created_at        REAL NOT NULL,
    UNIQUE (protocol_version, app_commit, model_run, model_seed, weights_sha256, priority_digest)
);
CREATE TABLE IF NOT EXISTS hand_assessments (
    id                   INTEGER PRIMARY KEY,
    user_id              INTEGER NOT NULL REFERENCES users(id),
    case_name            TEXT NOT NULL,
    patient              TEXT NOT NULL,
    visit                TEXT NOT NULL,
    side                 TEXT NOT NULL CHECK (side IN ('L', 'R')),
    tier                 TEXT NOT NULL CHECK (tier IN ('P1', 'P2', 'other', 'practice')),
    context_id           INTEGER NOT NULL REFERENCES contexts(id),
    status               TEXT NOT NULL DEFAULT 'phase1' CHECK (status IN ('phase1', 'phase2', 'done')),
    started_at           REAL NOT NULL,
    phase1_submitted_at  REAL,
    finished_at          REAL,
    note                 TEXT,
    UNIQUE (user_id, case_name)
);
CREATE TABLE IF NOT EXISTS phase1_scores (
    hand_id     INTEGER NOT NULL REFERENCES hand_assessments(id),
    joint       TEXT NOT NULL,
    score       INTEGER CHECK (score BETWEEN 0 AND 5),
    ungradable  INTEGER NOT NULL DEFAULT 0,
    confidence  TEXT CHECK (confidence IN ('rendah', 'sedang', 'tinggi')),
    updated_at  REAL NOT NULL,
    PRIMARY KEY (hand_id, joint),
    CHECK ((ungradable = 1 AND score IS NULL) OR ungradable = 0)
);
CREATE TABLE IF NOT EXISTS phase2_reviews (
    hand_id        INTEGER NOT NULL REFERENCES hand_assessments(id),
    joint          TEXT NOT NULL,
    model_grade    INTEGER NOT NULL,
    model_probs    TEXT NOT NULL,              -- JSON {grade: probability}
    range_lo       INTEGER NOT NULL,
    range_hi       INTEGER NOT NULL,
    model_set      TEXT NOT NULL,              -- JSON list of grades in the conformal set (before gap filling)
    flag           TEXT NOT NULL CHECK (flag IN ('blue', 'yellow')),
    blind_score    INTEGER,                    -- copy of the locked phase-1 score (NULL = not gradable)
    differs        INTEGER,                    -- blind score != model grade (NULL when not gradable)
    decision       TEXT CHECK (decision IN ('keep', 'revise')),
    revised_score  INTEGER CHECK (revised_score BETWEEN 0 AND 5),
    range_ok       INTEGER CHECK (range_ok IN (0, 1)),
    cam_rating     INTEGER CHECK (cam_rating BETWEEN 1 AND 5),
    updated_at     REAL NOT NULL,
    PRIMARY KEY (hand_id, joint),
    CHECK ((decision = 'revise') = (revised_score IS NOT NULL) OR decision IS NULL AND revised_score IS NULL)
);
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id),
    session    TEXT,                           -- browser session id: counts work sessions
    hand_id    INTEGER REFERENCES hand_assessments(id),
    phase      INTEGER CHECK (phase IN (1, 2)),
    joint      TEXT,
    kind       TEXT NOT NULL,
    payload    TEXT,                           -- JSON
    client_ts  REAL,
    server_ts  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS events_hand ON events (hand_id, server_ts);
CREATE INDEX IF NOT EXISTS events_user ON events (user_id, server_ts);
"""


# Phase 2 asks for a keep-or-revise decision, a range judgement and a CAM rating on every joint whose blind score
# differs from the model's grade (protocol); the other joints may be reviewed the same way but need not be.
INCOMPLETE_SQL = (
    'SELECT joint FROM phase2_reviews WHERE hand_id = ? AND differs = 1 '
    'AND (decision IS NULL OR range_ok IS NULL OR cam_rating IS NULL) ORDER BY joint'
)


MIGRATIONS = {  # from version -> SQL that brings it to version + 1
    1: """
ALTER TABLE users ADD COLUMN must_change_password INTEGER NOT NULL DEFAULT 0;
ALTER TABLE users ADD COLUMN failed_logins INTEGER NOT NULL DEFAULT 0;
ALTER TABLE users ADD COLUMN locked_until REAL;
ALTER TABLE users ADD COLUMN last_login_at REAL;
""",
}


class StoreError(Exception):
    """A change the protocol does not allow (locked phase, missing answers, bad value)."""


@dataclass(frozen=True)
class ModelSnapshot:
    """The model's outputs for one joint, as shown in phase 2."""

    grade: int
    probs: dict[int, float]  # grade -> probability (model classes only)
    range_lo: int
    range_hi: int
    model_set: tuple[int, ...]  # grades in the conformal set, before gap filling

    @property
    def flag(self) -> str:
        return 'blue' if self.range_lo == self.range_hi else 'yellow'


class Store:
    def __init__(self, path: str | Path, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = self._connect()
        try:
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, *MIGRATIONS, SCHEMA_VERSION):
                raise StoreError(f'{self.path}: schema version {version}, expected {SCHEMA_VERSION}')
            db.execute('PRAGMA journal_mode = WAL')
            while version in MIGRATIONS:
                db.executescript(f'BEGIN; {MIGRATIONS[version]} PRAGMA user_version = {version + 1}; COMMIT;')
                version += 1
            db.executescript(f'BEGIN; {SCHEMA} PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;')
        finally:
            db.close()

    # ------------------------------------------------------------------ plumbing

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys = ON')
        db.execute('PRAGMA busy_timeout = 10000')
        return db

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.execute('COMMIT')
        except BaseException:
            db.execute('ROLLBACK')
            raise
        finally:
            db.close()

    def _rows(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        db = self._connect()
        try:
            return [dict(r) for r in db.execute(sql, args)]
        finally:
            db.close()

    def _row(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        rows = self._rows(sql, args)
        return rows[0] if rows else None

    def _event(
        self,
        db: sqlite3.Connection,
        user_id: int,
        kind: str,
        hand_id: int | None = None,
        phase: int | None = None,
        joint: str | None = None,
        payload: dict | None = None,
        session: str | None = None,
        client_ts: float | None = None,
        now: float | None = None,
    ) -> None:
        db.execute(
            'INSERT INTO events (user_id, session, hand_id, phase, joint, kind, payload, client_ts, server_ts) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                user_id,
                session,
                hand_id,
                phase,
                joint,
                kind,
                json.dumps(payload, sort_keys=True) if payload is not None else None,
                client_ts,
                self.clock() if now is None else now,
            ),
        )

    # ------------------------------------------------------------------ users and sessions

    def create_user(
        self, username: str, display_name: str, password_hash: str, role: str, must_change_password: bool = False
    ) -> int:
        if role not in ROLES:
            raise StoreError(f'unknown role {role!r}')
        with self._tx() as db:
            pseudonym = None
            if role == 'expert':
                n = db.execute("SELECT COUNT(*) FROM users WHERE role = 'expert'").fetchone()[0]
                pseudonym = f'A{n + 1:02d}'
            try:
                cur = db.execute(
                    'INSERT INTO users (username, display_name, password_hash, role, pseudonym, created_at, '
                    'must_change_password) VALUES (?, ?, ?, ?, ?, ?, ?)',
                    (username, display_name, password_hash, role, pseudonym, self.clock(), int(must_change_password)),
                )
            except sqlite3.IntegrityError as exc:
                raise StoreError(f'username {username!r} already exists') from exc
            return int(cur.lastrowid)

    def user(self, user_id: int) -> dict | None:
        return self._row('SELECT * FROM users WHERE id = ?', (user_id,))

    def user_by_name(self, username: str) -> dict | None:
        return self._row('SELECT * FROM users WHERE username = ?', (username,))

    def users(self) -> list[dict]:
        return self._rows('SELECT * FROM users ORDER BY id')

    def set_active(self, user_id: int, active: bool) -> None:
        with self._tx() as db:
            db.execute('UPDATE users SET active = ? WHERE id = ?', (int(active), user_id))
            if not active:
                db.execute('UPDATE auth_sessions SET revoked = 1 WHERE user_id = ?', (user_id,))

    def set_password_hash(
        self, user_id: int, password_hash: str, must_change: bool = False, keep_token_hash: str | None = None
    ) -> None:
        """New password; every session of the user ends except ``keep_token_hash`` (the one that changed it)."""
        with self._tx() as db:
            db.execute(
                'UPDATE users SET password_hash = ?, must_change_password = ?, failed_logins = 0, locked_until = NULL '
                'WHERE id = ?',
                (password_hash, int(must_change), user_id),
            )
            db.execute(
                'UPDATE auth_sessions SET revoked = 1 WHERE user_id = ? AND token_hash IS NOT ?',
                (user_id, keep_token_hash),
            )
            self._event(db, user_id, 'password_set', payload={'must_change': must_change})

    def login_result(self, user_id: int, ok: bool, max_fails: int, lock_s: float) -> None:
        """Count a login attempt: success clears the failures; ``max_fails`` failures in a row lock for ``lock_s``."""
        now = self.clock()
        with self._tx() as db:
            if ok:
                db.execute(
                    'UPDATE users SET failed_logins = 0, locked_until = NULL, last_login_at = ? WHERE id = ?',
                    (now, user_id),
                )
                self._event(db, user_id, 'login')
                return
            n = db.execute('SELECT failed_logins FROM users WHERE id = ?', (user_id,)).fetchone()[0] + 1
            locked = now + lock_s if n >= max_fails else None
            db.execute(
                'UPDATE users SET failed_logins = ?, locked_until = ? WHERE id = ?',
                (0 if locked else n, locked, user_id),
            )
            self._event(db, user_id, 'login_failed', payload={'locked': locked is not None})

    def revoke_user_sessions(self, user_id: int) -> None:
        with self._tx() as db:
            db.execute('UPDATE auth_sessions SET revoked = 1 WHERE user_id = ?', (user_id,))

    def create_auth_session(self, token_hash: str, user_id: int, ttl_s: float) -> None:
        now = self.clock()
        with self._tx() as db:
            db.execute(
                'INSERT INTO auth_sessions (token_hash, user_id, created_at, last_seen_at, expires_at) '
                'VALUES (?, ?, ?, ?, ?)',
                (token_hash, user_id, now, now, now + ttl_s),
            )

    def auth_session(self, token_hash: str, idle_s: float) -> dict | None:
        """The live session's user, refreshing ``last_seen_at``; None if unknown, revoked, expired or idle too long."""
        now = self.clock()
        with self._tx() as db:
            row = db.execute(
                'SELECT s.*, u.active FROM auth_sessions s JOIN users u ON u.id = s.user_id WHERE token_hash = ?',
                (token_hash,),
            ).fetchone()
            if row is None or row['revoked'] or not row['active']:
                return None
            if now > row['expires_at'] or now - row['last_seen_at'] > idle_s:
                db.execute('UPDATE auth_sessions SET revoked = 1 WHERE token_hash = ?', (token_hash,))
                return None
            db.execute('UPDATE auth_sessions SET last_seen_at = ? WHERE token_hash = ?', (now, token_hash))
            return dict(row)

    def revoke_auth_session(self, token_hash: str) -> None:
        with self._tx() as db:
            row = db.execute('SELECT user_id FROM auth_sessions WHERE token_hash = ?', (token_hash,)).fetchone()
            db.execute('UPDATE auth_sessions SET revoked = 1 WHERE token_hash = ?', (token_hash,))
            if row is not None:
                self._event(db, row['user_id'], 'logout')

    def save_profile(
        self,
        user_id: int,
        profession: str,
        years_experience: float,
        svdh_familiarity: int,
        consent_version: str,
        profession_to_demo: bool,
    ) -> None:
        with self._tx() as db:
            db.execute(
                'INSERT OR REPLACE INTO expert_profiles VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    user_id,
                    profession,
                    years_experience,
                    svdh_familiarity,
                    self.clock(),
                    consent_version,
                    int(profession_to_demo),
                ),
            )
            self._event(db, user_id, 'consent', payload={'consent_version': consent_version})

    def profile(self, user_id: int) -> dict | None:
        return self._row('SELECT * FROM expert_profiles WHERE user_id = ?', (user_id,))

    # ------------------------------------------------------------------ contexts and hands

    def context_id(
        self,
        protocol_version: str,
        app_commit: str,
        model_run: str,
        model_seed: int,
        weights_sha256: str,
        priority_digest: str,
    ) -> int:
        key = (protocol_version, app_commit, model_run, model_seed, weights_sha256, priority_digest)
        with self._tx() as db:
            row = db.execute(
                'SELECT id FROM contexts WHERE protocol_version = ? AND app_commit = ? AND model_run = ? '
                'AND model_seed = ? AND weights_sha256 = ? AND priority_digest = ?',
                key,
            ).fetchone()
            if row:
                return int(row['id'])
            cur = db.execute(
                'INSERT INTO contexts (protocol_version, app_commit, model_run, model_seed, weights_sha256, '
                'priority_digest, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)',
                (*key, self.clock()),
            )
            return int(cur.lastrowid)

    def context(self, context_id: int) -> dict | None:
        return self._row('SELECT * FROM contexts WHERE id = ?', (context_id,))

    def start_hand(
        self,
        user_id: int,
        case_name: str,
        patient: str,
        visit: str,
        side: str,
        tier: str,
        context_id: int,
        session: str | None = None,
    ) -> int:
        """The hand's assessment id for this user, created on first opening; every opening is logged."""
        if tier not in TIERS:
            raise StoreError(f'unknown tier {tier!r}')
        with self._tx() as db:
            row = db.execute(
                'SELECT id, status FROM hand_assessments WHERE user_id = ? AND case_name = ?', (user_id, case_name)
            ).fetchone()
            if row:
                hand_id, phase = int(row['id']), {'phase1': 1, 'phase2': 2}.get(row['status'])
            else:
                cur = db.execute(
                    'INSERT INTO hand_assessments (user_id, case_name, patient, visit, side, tier, context_id, '
                    'started_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                    (user_id, case_name, patient, visit, side, tier, context_id, self.clock()),
                )
                hand_id, phase = int(cur.lastrowid), 1
            self._event(db, user_id, 'open_hand', hand_id, phase, session=session)
            return hand_id

    def hand(self, hand_id: int) -> dict | None:
        return self._row('SELECT * FROM hand_assessments WHERE id = ?', (hand_id,))

    def hands(self, user_id: int) -> list[dict]:
        return self._rows('SELECT * FROM hand_assessments WHERE user_id = ? ORDER BY started_at', (user_id,))

    def _hand_for(self, db: sqlite3.Connection, hand_id: int, status: str) -> sqlite3.Row:
        row = db.execute('SELECT * FROM hand_assessments WHERE id = ?', (hand_id,)).fetchone()
        if row is None:
            raise StoreError(f'hand {hand_id} not found')
        if row['status'] != status:
            raise StoreError(f'hand {hand_id} is in {row["status"]}, not {status}')
        return row

    # ------------------------------------------------------------------ phase 1

    def set_phase1(
        self,
        hand_id: int,
        joint: str,
        score: int | None,
        ungradable: bool = False,
        confidence: str | None = None,
        session: str | None = None,
        client_ts: float | None = None,
    ) -> None:
        if ungradable and score is not None:
            raise StoreError('a joint that is not gradable has no score')
        if score is not None and score not in GRADES:
            raise StoreError(f'score {score} is not 0-5')
        if confidence is not None and confidence not in CONFIDENCE:
            raise StoreError(f'unknown confidence {confidence!r}')
        with self._tx() as db:
            h = self._hand_for(db, hand_id, 'phase1')
            now = self.clock()
            db.execute(
                'INSERT OR REPLACE INTO phase1_scores VALUES (?, ?, ?, ?, ?, ?)',
                (hand_id, joint, score, int(ungradable), confidence, now),
            )
            payload = {'score': score, 'ungradable': ungradable, 'confidence': confidence}
            self._event(db, h['user_id'], 'score', hand_id, 1, joint, payload, session, client_ts, now)

    def phase1(self, hand_id: int) -> dict[str, dict]:
        rows = self._rows('SELECT * FROM phase1_scores WHERE hand_id = ?', (hand_id,))
        return {r['joint']: r for r in rows}

    def submit_phase1(
        self, hand_id: int, joints: list[str], snapshots: dict[str, ModelSnapshot], session: str | None = None
    ) -> None:
        """Lock the blind scores and copy the model's outputs for every joint into ``phase2_reviews``."""
        with self._tx() as db:
            h = self._hand_for(db, hand_id, 'phase1')
            scores = {r['joint']: r for r in db.execute('SELECT * FROM phase1_scores WHERE hand_id = ?', (hand_id,))}
            missing = [
                j for j in joints if j not in scores or (scores[j]['score'] is None and not scores[j]['ungradable'])
            ]
            if missing:
                raise StoreError(f'joints without a score: {", ".join(missing)}')
            if set(snapshots) != set(joints):
                raise StoreError('model outputs do not cover the same joints')
            now = self.clock()
            for j in joints:
                m, blind = snapshots[j], scores[j]['score']
                db.execute(
                    'INSERT INTO phase2_reviews (hand_id, joint, model_grade, model_probs, range_lo, range_hi, '
                    'model_set, flag, blind_score, differs, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (
                        hand_id,
                        j,
                        m.grade,
                        json.dumps({str(g): p for g, p in m.probs.items()}),
                        m.range_lo,
                        m.range_hi,
                        json.dumps(list(m.model_set)),
                        m.flag,
                        blind,
                        None if blind is None else int(blind != m.grade),
                        now,
                    ),
                )
            db.execute(
                "UPDATE hand_assessments SET status = 'phase2', phase1_submitted_at = ? WHERE id = ?", (now, hand_id)
            )
            self._event(db, h['user_id'], 'submit_phase1', hand_id, 1, session=session, now=now)

    # ------------------------------------------------------------------ phase 2

    def set_phase2(
        self,
        hand_id: int,
        joint: str,
        decision: str | None = None,
        revised_score: int | None = None,
        range_ok: bool | None = None,
        cam_rating: int | None = None,
        session: str | None = None,
        client_ts: float | None = None,
    ) -> None:
        """Replace the joint's phase-2 answers (all four, as the page holds them)."""
        if decision is not None and decision not in DECISIONS:
            raise StoreError(f'unknown decision {decision!r}')
        if (decision == 'revise') != (revised_score is not None):
            raise StoreError('a revised score is given exactly when the decision is revise')
        if revised_score is not None and revised_score not in GRADES:
            raise StoreError(f'score {revised_score} is not 0-5')
        if cam_rating is not None and not 1 <= cam_rating <= 5:
            raise StoreError('CAM rating is 1-5')
        with self._tx() as db:
            h = self._hand_for(db, hand_id, 'phase2')
            row = db.execute(
                'SELECT blind_score FROM phase2_reviews WHERE hand_id = ? AND joint = ?', (hand_id, joint)
            ).fetchone()
            if row is None:
                raise StoreError(f'joint {joint} is not part of hand {hand_id}')
            if decision == 'revise' and revised_score == row['blind_score']:
                raise StoreError('a revision must change the score')
            now = self.clock()
            db.execute(
                'UPDATE phase2_reviews SET decision = ?, revised_score = ?, range_ok = ?, cam_rating = ?, '
                'updated_at = ? WHERE hand_id = ? AND joint = ?',
                (
                    decision,
                    revised_score,
                    None if range_ok is None else int(range_ok),
                    cam_rating,
                    now,
                    hand_id,
                    joint,
                ),
            )
            payload = {'decision': decision, 'revised_score': revised_score, 'range_ok': range_ok, 'cam': cam_rating}
            self._event(db, h['user_id'], 'review', hand_id, 2, joint, payload, session, client_ts, now)

    def phase2(self, hand_id: int) -> dict[str, dict]:
        rows = self._rows('SELECT * FROM phase2_reviews WHERE hand_id = ?', (hand_id,))
        for r in rows:
            r['model_probs'] = {int(g): p for g, p in json.loads(r['model_probs']).items()}
            r['model_set'] = json.loads(r['model_set'])
        return {r['joint']: r for r in rows}

    def incomplete(self, hand_id: int) -> list[str]:
        """Joints that still block ``finish_hand``."""
        return [r['joint'] for r in self._rows(INCOMPLETE_SQL, (hand_id,))]

    def set_note(self, hand_id: int, note: str | None, session: str | None = None) -> None:
        """Store the hand's free note while phase 2 is open, so that it survives a lost connection. Blank = no note.
        The event records only the note's length."""
        note = (note or '').strip() or None
        with self._tx() as db:
            h = self._hand_for(db, hand_id, 'phase2')
            if note == h['note']:
                return
            now = self.clock()
            db.execute('UPDATE hand_assessments SET note = ? WHERE id = ?', (note, hand_id))
            payload = {'chars': len(note or '')}
            self._event(db, h['user_id'], 'note', hand_id, 2, payload=payload, session=session, now=now)

    def finish_hand(self, hand_id: int, note: str | None = None, session: str | None = None) -> None:
        """Lock the hand. ``note`` replaces the stored note when given; without it the stored note is kept."""
        with self._tx() as db:
            h = self._hand_for(db, hand_id, 'phase2')
            open_ = [r['joint'] for r in db.execute(INCOMPLETE_SQL, (hand_id,))]
            if open_:
                raise StoreError(f'joints that differ from the model and lack an answer: {", ".join(open_)}')
            now = self.clock()
            db.execute(
                "UPDATE hand_assessments SET status = 'done', finished_at = ?, note = COALESCE(?, note) WHERE id = ?",
                (now, (note or '').strip() or None, hand_id),
            )
            kept = db.execute('SELECT note FROM hand_assessments WHERE id = ?', (hand_id,)).fetchone()['note']
            self._event(db, h['user_id'], 'finish', hand_id, 2, payload={'note': bool(kept)}, session=session, now=now)

    # ------------------------------------------------------------------ events

    def log(
        self,
        user_id: int,
        kind: str,
        hand_id: int | None = None,
        phase: int | None = None,
        joint: str | None = None,
        payload: dict | None = None,
        session: str | None = None,
        client_ts: float | None = None,
    ) -> None:
        """A page event that changes no answer: opening a joint, a heartbeat, the tab hidden or shown, ..."""
        with self._tx() as db:
            self._event(db, user_id, kind, hand_id, phase, joint, payload, session, client_ts)

    def has_event(self, user_id: int, kind: str, phase: int | None = None) -> bool:
        """Whether the user ever logged an event of this kind (in this phase), e.g. a finished guide."""
        sql = 'SELECT 1 FROM events WHERE user_id = ? AND kind = ?' + (' AND phase = ?' if phase is not None else '')
        args = (user_id, kind) + ((phase,) if phase is not None else ())
        return bool(self._rows(sql + ' LIMIT 1', args))

    def events(self, hand_id: int | None = None, user_id: int | None = None) -> list[dict]:
        where, args = [], []
        if hand_id is not None:
            where.append('hand_id = ?')
            args.append(hand_id)
        if user_id is not None:
            where.append('user_id = ?')
            args.append(user_id)
        sql = 'SELECT * FROM events' + (' WHERE ' + ' AND '.join(where) if where else '') + ' ORDER BY server_ts, id'
        rows = self._rows(sql, tuple(args))
        for r in rows:
            r['payload'] = json.loads(r['payload']) if r['payload'] else None
        return rows
