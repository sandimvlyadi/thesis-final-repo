"""Change of password: required after a login with a temporary password, open to every account otherwise."""

from __future__ import annotations

import streamlit as st

import text_val as T
from ui import settings
from validation import auth, web

S = settings()
DB = web.store(str(web.files(S).db))
USER = web.current_user(S, DB)
if USER is None or USER['id'] is None:
    st.stop()
first = bool(USER['must_change_password'])

st.title(T.NAV_PASSWORD)
if first:
    st.info(T.PW_FIRST)
if st.session_state.pop('v_pw_done', False):
    st.success(T.PW_DONE)

with st.form('v_pw', clear_on_submit=True, width=420):
    current = st.text_input(T.PW_CURRENT, type='password', autocomplete='current-password')
    new = st.text_input(T.PW_NEW.format(n=auth.MIN_PASSWORD), type='password', autocomplete='new-password')
    again = st.text_input(T.PW_REPEAT, type='password', autocomplete='new-password')
    if st.form_submit_button(T.PW_SAVE, type='primary'):
        err = None
        if not auth.check_password(current, USER['password_hash']):
            err = 'current'
        elif len(new) < auth.MIN_PASSWORD:
            err = 'short'
        elif new != again:
            err = 'match'
        elif first and new == current:
            err = 'same'
        if err:
            st.error(T.PW_ERRORS[err])
        else:
            token = web.session_token()
            DB.set_password_hash(
                USER['id'], auth.hash_password(new), keep_token_hash=auth.token_hash(token) if token else None
            )
            st.session_state['v_pw_done'] = True
            st.rerun()
