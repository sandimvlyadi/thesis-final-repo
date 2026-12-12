"""Server entry point: the Streamlit app plus its own routes (st.App, Starlette).

    uv run --extra app streamlit run app/server.py --server.port 8601

- ``/masuk`` (GET, POST): the login page; a good password sets the HttpOnly session cookie.
- ``/keluar``: ends the session and clears the cookie.
- ``/api/activity`` (POST): heartbeats of the expert page, which trigger no rerun.

``streamlit run app/streamlit_app.py`` serves the pages without these routes: only for local work with
``THESIS_APP_DEV_USER``.
"""

from __future__ import annotations

from functools import lru_cache
from urllib.parse import parse_qs, urlparse

import streamlit as st
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

from settings import load_settings
from validation import auth, login_page, web
from validation.activity import Rejected, record
from validation.store import Store

MAX_FORM = 4096
NO_CACHE = {'Cache-Control': 'no-store', 'X-Frame-Options': 'DENY', 'Referrer-Policy': 'same-origin'}


@lru_cache(maxsize=1)
def _store() -> Store:
    return Store(web.files(load_settings()).db)


def _same_origin(request: Request) -> bool:
    """A form post from another site is refused (the browser sends Origin on POST)."""
    origin = request.headers.get('origin')
    return origin is None or urlparse(origin).netloc == request.headers.get('host')


def _page(message: str | None = None, username: str = '', status: int = 200) -> HTMLResponse:
    return HTMLResponse(login_page.render(message, username), status_code=status, headers=NO_CACHE)


async def login(request: Request) -> Response:
    if request.method == 'GET':
        return _page(request.query_params.get('m'))
    raw = await request.body()
    if len(raw) > MAX_FORM or not _same_origin(request):
        return Response(status_code=400)
    form = parse_qs(raw.decode('utf-8', 'replace'))
    username = form.get('username', [''])[0][:100]
    password = form.get('password', [''])[0][:200]
    try:
        token = await run_in_threadpool(auth.login, _store(), username, password)
    except auth.LoginFailed as exc:
        return _page(exc.reason, username, status=401)
    response = RedirectResponse('/', status_code=303, headers=NO_CACHE)
    response.set_cookie(
        auth.COOKIE,
        token,
        max_age=auth.TTL_S,
        httponly=True,
        secure=load_settings().cookie_secure,
        samesite='lax',
        path='/',
    )
    return response


async def logout(request: Request) -> Response:
    await run_in_threadpool(auth.logout, _store(), request.cookies.get(auth.COOKIE))
    response = RedirectResponse('/masuk?m=out', status_code=303, headers=NO_CACHE)
    response.delete_cookie(auth.COOKIE, path='/')
    return response


async def activity(request: Request) -> Response:
    raw = await request.body()
    try:
        await run_in_threadpool(record, _store(), raw)
    except Rejected:
        return Response(status_code=403)
    return Response(status_code=204)


app = st.App(
    'streamlit_app.py',
    routes=[
        Route('/masuk', login, methods=['GET', 'POST']),
        Route('/keluar', logout, methods=['GET']),
        Route('/api/activity', activity, methods=['POST']),
    ],
)
