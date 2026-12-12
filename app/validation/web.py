"""What the validation pages share: the locked study files, the current user, the context id and the hand list."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from settings import Settings
from sim.catalog import PatientEntry
from validation import auth, practice
from validation.model_outputs import ModelOutputs
from validation.priority import verify
from validation.store import Store

PROTOCOL_VERSION = '0.1'
CONSENT_VERSION = 'draf-0'  # text in app/consent/<version>.md; a new text gets a new version
MODEL_RUN = '261210212642_done_rtx_final'  # protocol: experts see rtx_final, seed 42; experts cannot change it
MODEL_SEED = 42
SPLIT = 'test'
REPO = Path(__file__).resolve().parents[2]
DEMO_NAME = 'Contoh (demo)'
DEV_NAME = 'Uji coba lokal'


@dataclass(frozen=True)
class Files:
    priority: Path
    model: Path
    db: Path
    practice: Path
    practice_model: Path

    @property
    def ready(self) -> bool:
        return all(f.is_file() for f in (self.priority, self.model, self.practice, self.practice_model))


def files(s: Settings) -> Files:
    d = s.validation_dir
    model = f'model_{MODEL_RUN}_s{MODEL_SEED}'
    return Files(
        d / 'priority_v1.json',
        d / f'{model}.npz',
        d / 'validation.sqlite',
        d / 'practice_v1.json',
        d / f'{model}_practice.npz',
    )


@st.cache_resource(show_spinner=False)
def store(path: str) -> Store:
    return Store(path)


@st.cache_resource(show_spinner=False)
def model_outputs(path: str) -> ModelOutputs:
    return ModelOutputs.load(Path(path))


@st.cache_data(show_spinner=False)
def priority(path: str) -> dict:
    doc = json.loads(Path(path).read_text())
    if not verify(doc):
        raise ValueError(f'{path}: digest does not match its content')
    return doc


@st.cache_data(show_spinner=False)
def practice_doc(path: str) -> dict:
    doc = json.loads(Path(path).read_text())
    if not practice.verify(doc):
        raise ValueError(f'{path}: digest does not match its content')
    return doc


@st.cache_resource(show_spinner=False)
def app_commit() -> str:
    """Short git commit of the running code, with ``+dirty`` when the tree has local changes."""
    try:
        head = subprocess.run(
            ['git', 'rev-parse', '--short=12', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ['git', 'status', '--porcelain', '--untracked-files=no'], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
        return head + ('+dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def context_id(st_: Store, doc: dict, mo: ModelOutputs) -> int:
    m = mo.meta
    return st_.context_id(PROTOCOL_VERSION, app_commit(), m['run'], int(m['seed']), m['weights_sha256'], doc['digest'])


def session_id() -> str:
    """One id per browser session, to count work sessions."""
    if 'v_session' not in st.session_state:
        st.session_state['v_session'] = uuid.uuid4().hex
    return st.session_state['v_session']


def session_token() -> str | None:
    """The login cookie of this browser session (read when the session was opened)."""
    return st.context.cookies.get(auth.COOKIE)


def current_user(s: Settings, st_: Store | None) -> dict | None:
    """The logged-in user, from the session cookie. With ``THESIS_APP_DEV_USER`` set (local work only): that trial
    account, a superadmin made on first use whose answers are left out of the analysis; without a database it is
    a stand-in that only opens the simulation."""
    if s.dev_user:
        if st_ is None:
            return {
                'id': None,
                'username': s.dev_user,
                'display_name': DEV_NAME,
                'role': 'superadmin',
                'must_change_password': 0,
                'pseudonym': None,
            }
        user = st_.user_by_name(s.dev_user)
        if user is None:
            st_.create_user(s.dev_user, DEV_NAME, '!', 'superadmin')
            user = st_.user_by_name(s.dev_user)
        return user
    if st_ is None:
        return None
    return auth.session_user(st_, session_token())


@dataclass(frozen=True)
class HandRow:
    rank: int  # the patient's rank in the priority list
    tier: str
    case: str
    patient: str
    visit: str
    date: str
    side: str


def hand_rows(doc: dict, patients: dict[str, PatientEntry]) -> list[HandRow]:
    """Every hand of the split with its priority tier, in priority order (then date, then side)."""
    tier_of: dict[str, tuple[int, str]] = {}
    for e in doc['entries']:
        for case in e['cases']:
            tier_of[case] = (e['rank'], e['tier'])
    rows = []
    for p in patients.values():
        for v in p.visits.values():
            for side, h in v.hands.items():
                rank, tier = tier_of.get(h.case, (10_000, 'other'))
                rows.append(HandRow(rank, tier, h.case, p.patient, v.visit, v.date, side))
    return sorted(rows, key=lambda r: (r.rank, r.date, r.side))


def consent_text(version: str = CONSENT_VERSION) -> str:
    return (REPO / 'app' / 'consent' / f'{version}.md').read_text(encoding='utf-8')


def practice_row(doc: dict, patients: dict[str, PatientEntry]) -> HandRow:
    """The practice hand as a row of the list (validation split, tier ``practice``)."""
    p = patients[doc['patient']]
    for v in p.visits.values():
        for side, h in v.hands.items():
            if h.case == doc['case']:
                return HandRow(0, 'practice', h.case, p.patient, v.visit, v.date, side)
    raise KeyError(doc['case'])


DEMO_DIR = Path(tempfile.gettempdir()) / 'svdh-demo'
DEMO_KEEP_S = 12 * 3600


def demo_store() -> tuple[Store, dict]:
    """A throw-away database for one browser session of a demo account, so supervisors and examiners can try the
    expert flow: nothing reaches the study database, and files older than 12 hours are removed."""
    if 'v_demo' not in st.session_state:
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for old in DEMO_DIR.glob('*.sqlite*'):
            if now - old.stat().st_mtime > DEMO_KEEP_S:
                old.unlink(missing_ok=True)
        db = Store(DEMO_DIR / f'{session_id()}.sqlite')
        db.create_user('contoh', DEMO_NAME, '!', 'demo')
        st.session_state['v_demo'] = db
    db = st.session_state['v_demo']
    return db, db.user_by_name('contoh')
