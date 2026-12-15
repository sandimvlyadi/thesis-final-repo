"""Entry point and page navigation. Served with its login and activity routes by ``app/server.py``:

    uv run --extra app --env-file .env streamlit run app/server.py

Which pages a user sees depends on the role (protocol: "Akses per peran"). Without a live session the only page
sends the browser to ``/masuk``. ``THESIS_APP_DEV_USER`` (local work only) skips the login.
"""

from __future__ import annotations

import streamlit as st

import text_val as T
from components import redirect
from ui import settings
from validation import web

st.set_page_config(page_title='Simulasi model skor erosi SvdH', page_icon=':material/biotech:', layout='wide')

S = settings()
F = web.files(S)
DB = web.store(str(F.db)) if F.ready else None
USER = web.current_user(S, DB)

# The page scripts live in views/, not pages/: with a pages/ folder next to this file Streamlit treats the first run
# after a server start as a v1 multipage app and shows a "Page not found" toast for deep links such as /validasi.
SIM = st.Page('views/simulation.py', title=T.NAV_SIM, icon=':material/biotech:')
PRED = st.Page('views/predict.py', title=T.NAV_PRED, icon=':material/radiology:', url_path='prediksi')
VAL = st.Page('views/expert.py', title=T.NAV_VAL, icon=':material/fact_check:', url_path='validasi')
VAL_DEMO = st.Page('views/expert.py', title=T.NAV_VAL_DEMO, icon=':material/fact_check:', url_path='validasi')
PASSWORD = st.Page('views/password.py', title=T.NAV_PASSWORD, icon=':material/password:', url_path='password')
DASH = st.Page('views/dashboard.py', title=T.NAV_DASH, icon=':material/monitoring:', url_path='dashboard')
ACCOUNTS = st.Page('views/accounts.py', title=T.NAV_ACCOUNTS, icon=':material/group:', url_path='akun')
CONSENT = st.Page('views/consent.py', title=T.NAV_CONSENT, icon=':material/assignment:', url_path='persetujuan')


def to_login() -> None:
    st.info(T.TO_LOGIN)
    st.link_button(T.TO_LOGIN_BUTTON, '/masuk')
    redirect('v_redirect', '/masuk?m=expired' if web.session_token() else '/masuk')


def _logout() -> None:
    st.session_state['v_logout'] = True


def account_box(user: dict) -> None:
    st.sidebar.caption(f'{user["display_name"]} · {T.ROLE_NAMES[user["role"]]}')
    if not S.dev_user:
        st.sidebar.button(T.LOGOUT, icon=':material/logout:', on_click=_logout)
        if st.session_state.pop('v_logout', False):
            redirect('v_redirect', '/keluar')


def pages(user: dict) -> list:
    if S.dev_user:
        return [SIM, PRED, VAL, DASH, ACCOUNTS] if DB is not None else [SIM, PRED]
    if user['must_change_password']:
        return [PASSWORD]
    if user['role'] == 'expert' and DB.profile(user['id']) is None:
        return [CONSENT]  # no scoring before consent
    by_role = {
        'superadmin': [SIM, PRED, VAL, DASH, ACCOUNTS, PASSWORD],
        'expert': [VAL, PASSWORD],
        'demo': [SIM, PRED, VAL_DEMO, DASH, PASSWORD],
    }
    return by_role[user['role']]


if USER is None:
    if not F.ready:
        st.error(T.NOT_READY.format(d=S.validation_dir))
        st.stop()
    page = st.navigation([st.Page(to_login, title=T.NAV_LOGIN, icon=':material/login:')], position='hidden')
else:
    page = st.navigation(pages(USER))
    account_box(USER)
    st.sidebar.caption(T.FOOTER)
page.run()
