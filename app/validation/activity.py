"""Activity signals from the browser (protocol: "Pengukuran waktu dan penanganan idle").

The page asks for a token per browser session (``grant``) and hands it to a small browser component that posts
``heartbeat`` every 15 s while the tab is visible and the expert is active, and ``hidden`` / ``shown`` when the tab
or the window loses or gets focus. ``/api/activity`` checks the token and that the hand belongs to the token's user
and is in the posted phase, then writes the event to the store. Signals never trigger a Streamlit rerun.

Tokens live in this process only: a server restart ends every browser session anyway.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from dataclasses import dataclass

from validation.store import Store

KINDS = frozenset({'heartbeat', 'hidden', 'shown'})
TTL_S = 12 * 3600
MAX_BODY = 2048
PHASE_STATUS = {1: 'phase1', 2: 'phase2'}


@dataclass(frozen=True)
class Grant:
    user_id: int
    session: str
    expires: float


_GRANTS: dict[str, Grant] = {}
_LOCK = threading.Lock()


def grant(user_id: int, session: str, now: float | None = None) -> str:
    now = time.time() if now is None else now
    token = secrets.token_urlsafe(24)
    with _LOCK:
        for k in [k for k, g in _GRANTS.items() if g.expires < now]:
            del _GRANTS[k]
        _GRANTS[token] = Grant(user_id, session, now + TTL_S)
    return token


def resolve(token: str, now: float | None = None) -> Grant | None:
    now = time.time() if now is None else now
    with _LOCK:
        g = _GRANTS.get(token)
    return g if g is not None and g.expires >= now else None


class Rejected(ValueError):
    pass


def record(store: Store, raw: bytes, now: float | None = None) -> None:
    """Validate one posted signal and log it; raises ``Rejected`` for anything off."""
    if len(raw) > MAX_BODY:
        raise Rejected('body too large')
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise Rejected('not JSON') from exc
    if not isinstance(body, dict):
        raise Rejected('not an object')
    g = resolve(str(body.get('token', '')), now)
    if g is None:
        raise Rejected('unknown token')
    kind, hand_id, phase = body.get('kind'), body.get('hand_id'), body.get('phase')
    if kind not in KINDS or not isinstance(hand_id, int) or phase not in PHASE_STATUS:
        raise Rejected('bad fields')
    hand = store.hand(hand_id)
    if hand is None or hand['user_id'] != g.user_id or hand['status'] != PHASE_STATUS[phase]:
        raise Rejected('hand not open for this user and phase')
    joint = body.get('joint')
    joint = joint if isinstance(joint, str) and len(joint) <= 8 else None
    client_ts = body.get('client_ts')
    client_ts = float(client_ts) if isinstance(client_ts, (int, float)) else None
    store.log(g.user_id, kind, hand_id, phase, joint, session=g.session, client_ts=client_ts)
