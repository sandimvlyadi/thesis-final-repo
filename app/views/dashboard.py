"""Progress of the expert validation. Superadmin: every expert with name and pseudonym. Demo: the same progress
without names, experts numbered, a profession only where the expert agreed (protocol: "Akses per peran")."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime

import pandas as pd
import streamlit as st

import text_val as T
from ui import fmt_date, settings, split_index
from validation import export, progress, web

S = settings()
F = web.files(S)
DB = web.store(str(F.db))
USER = web.current_user(S, DB)
if USER is None or USER['role'] not in ('superadmin', 'demo'):
    st.stop()
FULL = USER['role'] == 'superadmin'
DOC = web.priority(str(F.priority))
ROWS = web.hand_rows(DOC, split_index(str(S.be_root), web.SPLIT, S.joints))
TOTAL = {t: sum(r.tier == t for r in ROWS) for t in progress.TIERS}
P1 = [r for r in ROWS if r.tier == 'P1']
STATUS_CSS = {
    'done': 'background-color: rgba(81, 207, 102, 0.28)',
    'phase1': 'background-color: rgba(252, 196, 25, 0.28)',
    'phase2': 'background-color: rgba(252, 196, 25, 0.28)',
}


def when(ts: float | None) -> str:
    return T.HIDDEN if ts is None else datetime.fromtimestamp(ts).strftime('%d-%m-%Y %H:%M')


def minutes(v: float | None) -> str:
    return T.HIDDEN if v is None else f'{v:.1f}'


def name_of(i: int, e: progress.ExpertProgress) -> str:
    return e.user['pseudonym'] if FULL else T.EXPERT_N.format(n=i + 1)


def profession(e: progress.ExpertProgress) -> str:
    if e.profile is None or not (FULL or e.profile['profession_to_demo']):
        return T.HIDDEN
    return T.PROFESSIONS.get(e.profile['profession'], e.profile['profession'])


st.title(T.DASH_TITLE)
experts = progress.expert_progress(DB)
if not experts:
    st.info(T.DASH_NO_EXPERTS)
    st.stop()

complete = sum(e.done['P1'] == TOTAL['P1'] for e in experts)
st.metric(T.DASH_TARGET, f'{complete} / {len(experts)}')

st.subheader(T.DASH_EXPERTS)
if not FULL:
    st.caption(T.DASH_DEMO_NOTE)
table = {T.COL_EXPERT: [name_of(i, e) for i, e in enumerate(experts)]}
if FULL:
    table[T.COL_NAME] = [e.user['display_name'] for e in experts]
table |= {
    T.COL_PROFESSION: [profession(e) for e in experts],
    T.COL_PRACTICE: [T.STATUS[e.practice] for e in experts],
    T.COL_P1: [f'{e.done["P1"]} / {TOTAL["P1"]}' for e in experts],
    T.COL_P2: [f'{e.done["P2"]} / {TOTAL["P2"]}' for e in experts],
    T.COL_OTHER: [str(e.done['other']) for e in experts],
    T.COL_BUSY: [str(e.busy) for e in experts],
    T.COL_T1: [minutes(e.active_min[1]) for e in experts],
    T.COL_T2: [minutes(e.active_min[2]) for e in experts],
}
if FULL:
    table[T.COL_YEARS] = [T.HIDDEN if e.profile is None else f'{e.profile["years_experience"]:g}' for e in experts]
    table[T.COL_CONSENT] = [when(None if e.profile is None else e.profile['consent_at']) for e in experts]
    table[T.COL_LAST] = [when(e.user['last_login_at']) for e in experts]
st.dataframe(pd.DataFrame(table), hide_index=True, width='stretch')

st.subheader(T.DASH_P1)
names = [name_of(i, e) for i, e in enumerate(experts)]
grid = pd.DataFrame(
    {T.COL_HAND: [f'{r.patient} · {fmt_date(r.date)} · {T.SIDES[r.side]}' for r in P1]}
    | {n: [T.STATUS[e.statuses.get(r.case)] for r in P1] for n, e in zip(names, experts, strict=True)}
)
raw = {n: [e.statuses.get(r.case) for r in P1] for n, e in zip(names, experts, strict=True)}
styled = grid.style.apply(lambda col: [STATUS_CSS.get(s, '') for s in raw.get(col.name, [None] * len(col))], axis=0)
st.dataframe(styled, hide_index=True, width='stretch')

if FULL:
    st.subheader(T.DASH_CONTEXT)
    mo = web.model_outputs(str(F.model))
    ctx = {
        'protocol': web.PROTOCOL_VERSION,
        'commit': web.app_commit(),
        'model': f'{mo.meta["run"]}, seed {mo.meta["seed"]}',
        'weights': mo.meta['weights_sha256'],
        'priority': DOC['digest'],
        'practice': web.practice_doc(str(F.practice))['digest'],
        'consent': web.CONSENT_VERSION,
    }
    st.dataframe(
        pd.DataFrame({T.CTX_ITEM: [T.CTX_ROWS[k] for k in ctx], T.CTX_VALUE: list(ctx.values())}),
        hide_index=True,
        width='stretch',
    )

if FULL:
    st.subheader(T.DASH_EXPORT)
    st.caption(T.DASH_EXPORT_NOTE)
    if st.button(T.EXPORT_PREPARE):
        extra = {
            'exported_by': 'dashboard',
            'export_commit': web.app_commit(),
            'practice_digest': web.practice_doc(str(F.practice))['digest'],
        }
        files = export.build(DB, DOC, extra, S.joints)
        manifest = json.loads(files['manifest.json'])
        data = export.to_zip(files)
        DB.log(USER['id'], 'export', payload={'sha256': hashlib.sha256(data).hexdigest(), **manifest['counts']})
        st.session_state['v_export'] = (export.file_name(time.time(), manifest['simulated']), data, manifest)
    if 'v_export' in st.session_state:
        name, data, manifest = st.session_state['v_export']
        c = manifest['counts']
        st.caption(T.EXPORT_SUMMARY.format(experts=c['experts'], hands=c['hands'], rows=c['phase1_rows']))
        st.download_button(T.EXPORT_DOWNLOAD.format(name=name), data, file_name=name, mime='application/zip')
