"""Entry point: ``uv run --extra app streamlit run app/streamlit_app.py``."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title='Simulasi model skor erosi SvdH', page_icon=':material/biotech:', layout='wide')

page = st.navigation(
    [
        st.Page('pages/simulation.py', title='Simulasi satu sendi', icon=':material/biotech:'),
        st.Page('pages/expert.py', title='Validasi ahli', icon=':material/fact_check:', url_path='validasi'),
    ]
)
page.run()
