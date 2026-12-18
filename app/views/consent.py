"""Informed consent and a short profile, once per expert before any scoring (protocol: "Peserta")."""

from __future__ import annotations

import streamlit as st

import text_val as T
from ui import settings
from validation import web

S = settings()
DB = web.store(str(web.files(S).db))
USER = web.current_user(S, DB)
if USER is None or USER['id'] is None:
    st.stop()

st.title(T.CONSENT_TITLE)
try:
    text = web.consent_text(S.contact)
except web.ConsentError:
    st.error(T.CONSENT_NO_CONTACT, icon=':material/error:')
    st.stop()
with st.container(border=True, height=420):
    st.markdown(text)

st.subheader(T.PROFILE_TITLE)
with st.form('v_consent', width=560):
    profession = st.selectbox(
        T.PROFESSION, list(T.PROFESSIONS), format_func=T.PROFESSIONS.get, index=None, placeholder=T.PROFESSION_PICK
    )
    other = st.text_input(T.PROFESSION_OTHER, max_chars=60)
    years = st.number_input(T.YEARS, min_value=0, max_value=60, step=1, value=0)
    familiarity = st.segmented_control(T.FAMILIARITY, [1, 2, 3, 4, 5])
    st.caption(T.FAMILIARITY_SCALE)
    to_demo = st.checkbox(T.TO_DEMO)
    agree = st.checkbox(T.AGREE)
    if st.form_submit_button(T.CONSENT_SAVE, type='primary'):
        name = other.strip() if profession == 'lainnya' else profession
        if not (name and familiarity and agree):
            st.error(T.CONSENT_MISSING)
        else:
            DB.save_profile(USER['id'], name, float(years), int(familiarity), web.CONSENT_VERSION, to_demo)
            st.rerun()
