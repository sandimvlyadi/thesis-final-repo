"""Server entry point: the Streamlit app plus the activity endpoint (st.App, Starlette routes).

    uv run --extra app streamlit run app/server.py --server.port 8601

``streamlit run app/streamlit_app.py`` still works for the simulation alone, but without ``/api/activity`` the
expert page records no heartbeats.
"""

from __future__ import annotations

from functools import lru_cache

import streamlit as st
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from settings import load_settings
from validation import web
from validation.activity import Rejected, record
from validation.store import Store


@lru_cache(maxsize=1)
def _store() -> Store:
    return Store(web.files(load_settings()).db)


async def activity(request: Request) -> Response:
    raw = await request.body()
    try:
        await run_in_threadpool(record, _store(), raw)
    except Rejected:
        return Response(status_code=403)
    return Response(status_code=204)


app = st.App('streamlit_app.py', routes=[Route('/api/activity', activity, methods=['POST'])])
