"""Account management for the superadmin: new accounts with a temporary password, password reset, deactivation
and ending every session of an account. There is no public sign-up (protocol: "Privasi, keamanan data")."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd
import streamlit as st

import text_val as T
from ui import settings
from validation import auth, web
from validation.store import ROLES, StoreError

S = settings()
DB = web.store(str(web.files(S).db))
USER = web.current_user(S, DB)
if USER is None or USER['role'] != 'superadmin':
    st.stop()
USERNAME = re.compile(r'^[a-z0-9._-]{3,32}$')


def when(ts: float | None) -> str:
    return T.HIDDEN if ts is None else datetime.fromtimestamp(ts).strftime('%d-%m-%Y %H:%M')


st.title(T.ACC_TITLE)
notice = st.session_state.pop('v_acc_notice', None)
if notice:
    st.success(notice)

with st.form('v_acc_new', clear_on_submit=True, width=520):
    st.markdown(f'**{T.ACC_NEW}**')
    name = st.text_input(T.ACC_NAME, max_chars=80)
    username = st.text_input(T.ACC_USERNAME, max_chars=32)
    role = st.segmented_control(T.ACC_ROLE, list(ROLES), format_func=T.ROLE_NAMES.get, default='expert')
    if st.form_submit_button(T.ACC_CREATE, type='primary'):
        username = username.strip().lower()
        if not name.strip() or not USERNAME.match(username) or role is None:
            st.error(T.ACC_MISSING)
        else:
            password = auth.temporary_password()
            try:
                DB.create_user(username, name.strip(), auth.hash_password(password), role, must_change_password=True)
            except StoreError as exc:
                st.error(str(exc))
            else:
                st.session_state['v_acc_notice'] = T.ACC_CREATED.format(u=username, p=password)
                st.rerun()

st.subheader(T.ACC_LIST)
users = DB.users()
st.dataframe(
    pd.DataFrame(
        {
            T.COL_USERNAME: [u['username'] for u in users],
            T.COL_NAME: [u['display_name'] for u in users],
            T.COL_ROLE: [T.ROLE_NAMES[u['role']] for u in users],
            T.COL_PSEUDONYM: [u['pseudonym'] or T.HIDDEN for u in users],
            T.COL_ACTIVE: [T.YES_NO_TEXT[bool(u['active'])] for u in users],
            T.COL_MUST_CHANGE: [T.YES_NO_TEXT[bool(u['must_change_password'])] for u in users],
            T.COL_LAST: [when(u['last_login_at']) for u in users],
        }
    ),
    hide_index=True,
    width='stretch',
)

by_id = {u['id']: u for u in users}
pick = st.selectbox(
    T.ACC_PICK,
    list(by_id),
    index=None,
    placeholder=T.ACC_PICK_HINT,
    format_func=lambda i: f'{by_id[i]["username"]} · {by_id[i]["display_name"]}',
    width=520,
)
if pick is not None:
    u = by_id[pick]
    a, b, c = st.columns(3, width=720)
    if a.button(T.ACC_RESET, icon=':material/key:', width='stretch'):
        password = auth.temporary_password()
        DB.set_password_hash(pick, auth.hash_password(password), must_change=True)
        st.session_state['v_acc_notice'] = T.ACC_RESET_DONE.format(u=u['username'], p=password)
        st.rerun()
    if pick == USER['id']:
        b.button(T.ACC_DEACTIVATE, disabled=True, help=T.ACC_SELF, width='stretch')
    elif b.button(
        T.ACC_DEACTIVATE if u['active'] else T.ACC_ACTIVATE,
        icon=':material/block:' if u['active'] else ':material/check_circle:',
        width='stretch',
    ):
        DB.set_active(pick, not u['active'])
        st.rerun()
    if c.button(T.ACC_REVOKE, icon=':material/logout:', width='stretch'):
        DB.revoke_user_sessions(pick)
        st.session_state['v_acc_notice'] = T.ACC_REVOKED.format(u=u['username'])
        st.rerun()
