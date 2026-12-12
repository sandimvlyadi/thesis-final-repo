"""What the validation pages share: the locked study files, the current user, the context id and the hand list."""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from settings import Settings
from sim.catalog import PatientEntry
from validation.model_outputs import ModelOutputs
from validation.priority import verify
from validation.store import Store

PROTOCOL_VERSION = '0.1'
MODEL_RUN = '261210212642_done_rtx_final'  # protocol: experts see rtx_final, seed 42; experts cannot change it
MODEL_SEED = 42
SPLIT = 'test'
REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Files:
    priority: Path
    model: Path
    db: Path

    @property
    def ready(self) -> bool:
        return self.priority.is_file() and self.model.is_file()


def files(s: Settings) -> Files:
    d = s.validation_dir
    return Files(d / 'priority_v1.json', d / f'model_{MODEL_RUN}_s{MODEL_SEED}.npz', d / 'validation.sqlite')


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


def current_user(s: Settings, st_: Store) -> dict | None:
    """The logged-in user. Until login exists (V3), only the local trial account named by ``THESIS_APP_DEV_USER``,
    created on first use as a superadmin, whose answers are left out of the analysis."""
    if not s.dev_user:
        return None
    user = st_.user_by_name(s.dev_user)
    if user is None:
        st_.create_user(s.dev_user, 'Uji coba lokal', '!', 'superadmin')
        user = st_.user_by_name(s.dev_user)
    return user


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
