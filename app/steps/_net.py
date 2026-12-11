"""Shared pieces of steps 4-8 (inside the network): the cached trace, feature-map images, tables and picking."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import streamlit as st

import text_id as T
from components import trigger_value
from sim.forward import Geometry, Trace, checkpoint_path, geometries, load_model, run_trace
from sim.recipe import load_recipe
from steps import Ctx
from thesis_final.data.transforms import to_tensor
from ui import legend, num, set_pos, tex

VIEW = 440  # target on-screen side of a map, in CSS pixels
AREA = 10  # rows and columns of numbers shown around the selected cell


@st.cache_resource(show_spinner=False, max_entries=2)
def _model(weights_run: str, seed: int, num_classes: int):
    run = Path(weights_run)
    return load_model(checkpoint_path(run, seed), load_recipe(run).cfg.backbone, num_classes)


@st.cache_resource(show_spinner=False, max_entries=6)
def _trace(weights_run: str, seed: int, num_classes: int, img: np.ndarray, in_ch: int, norm: str) -> Trace:
    """``img``: the resized uint8 ROI. About 60 MB per entry."""
    x = to_tensor(img, in_ch, norm).numpy()
    return run_trace(_model(weights_run, seed, num_classes), x)


@st.cache_resource(show_spinner=False, max_entries=2)
def _geometry(weights_run: str, seed: int, num_classes: int, size: int) -> dict[str, Geometry]:
    return geometries(_model(weights_run, seed, num_classes), size)


def network(ctx: Ctx):
    """``(model, trace, geometry)`` for the selected run, seed and joint, or ``None`` when the run has no weights."""
    if not ctx.run.has_weights:
        st.info(T.NET_NO_WEIGHTS)
        return None
    key = (str(ctx.run.weights_run), ctx.seed, len(ctx.s.classes))
    rec = ctx.recipe
    with st.spinner(T.NET_RUNNING):
        tr = _trace(*key, ctx.roi_in, rec.in_channels, rec.normalize)
    return _model(*key), tr, _geometry(*key, rec.input_size)


# ------------------------------------------------------------------ display helpers


def to_u8(m: np.ndarray) -> np.ndarray:
    """A feature map as grey levels: its own minimum is black, its maximum white."""
    lo, hi = float(m.min()), float(m.max())
    if hi <= lo:
        return np.zeros(m.shape, np.uint8)
    return np.round((m - lo) / (hi - lo) * 255).astype(np.uint8)


def scale_note(maps: list[tuple[str, np.ndarray]], raw: str | None = None) -> None:
    """Caption under min-max-scaled pictures: each map's own range, so grey levels are not read across maps."""
    parts = ([raw] if raw else []) + [
        T.MAP_RANGE.format(name=name, lo=num(float(m.min()), 4), hi=num(float(m.max()), 4)) for name, m in maps
    ]
    st.caption(T.MAP_SCALE.format(maps='; '.join(parts)))


def scale_for(size: int, view: int = VIEW) -> int:
    return max(1, -(-view // size))


def pick(key: str, jump: int) -> Callable[[], None]:
    """Callback: a click on cell (row, column) of a map whose cells are ``jump`` input pixels apart selects the
    input pixel under that cell's centre."""

    def _cb() -> None:
        p = trigger_value(key, 'picked')
        if p:
            set_pos(jump * p.get('y', p.get('r')), jump * p.get('x', p.get('k')))

    return _cb


STEM_CHANNEL = ('ch_s4', 'ch_s5', 'ch_s6')  # steps 4-6 show the same 64 channels: their sliders move together


def channel(key: str, n: int, default: int, group: tuple[str, ...] = (), note: str | None = None) -> int:
    """Channel slider (0-based, as in the model); keeps the user's choice while it is in range. Sliders in ``group``
    follow each other. ``note`` (where the channels and the default come from) is shown under the slider."""

    def ok(k: str) -> bool:
        v = st.session_state.get(k)
        return isinstance(v, int) and 0 <= v < n

    if not ok(key):
        st.session_state[key] = next((st.session_state[k] for k in group if ok(k)), int(default))

    def sync() -> None:
        for k in group:
            if k != key:
                st.session_state[k] = st.session_state[key]

    value = st.slider(T.NET_CHANNEL.format(n=n), 0, n - 1, key=key, on_change=sync if group else None)
    if note:
        st.caption(note)
    return value


def position(g: Geometry, y_in: int, x_in: int) -> list[tuple[str, str]]:
    """Show how the selected input pixel maps to a position (x, y) on a feature map whose positions are ``g.jump``
    input pixels apart; return the legend entries for the symbols it uses."""
    jump, half = g.jump, g.jump // 2
    st.markdown(T.POS_FROM_INPUT)
    st.latex(
        r'x = \left\lfloor \frac{x_\text{input} + J/2}{J} \right\rfloor \qquad '
        r'y = \left\lfloor \frac{y_\text{input} + J/2}{J} \right\rfloor'
    )
    parts, clamped = [], False
    for name, p in (('x', x_in), ('y', y_in)):
        raw, val = (p + half) // jump, g.index(p)
        part = rf'{name} = \left\lfloor \frac{{{p} + {half}}}{{{jump}}} \right\rfloor = {raw}'
        if raw != val:
            part += rf' \to {val}'
            clamped = True
        parts.append(part)
    st.latex(r' \qquad '.join(parts))
    n_strides = jump.bit_length() - 1
    why = T.LG_J_STEM if n_strides == 1 else T.LG_J_PROD.format(expr=' × '.join(['2'] * n_strides))
    items = [
        (r'$x_\text{input}, y_\text{input}$', T.LG_XY_IN.format(x=x_in, y=y_in)),
        (r'$J$', T.LG_J.format(j=jump, why=why)),
    ]
    if clamped:
        items.append((r'$\to$', T.LG_CLAMP.format(last=g.size - 1)))
    return items


def rows_of(
    m: np.ndarray,
    rr: range,
    cc: range,
    digits: int,
    cls: Callable[[int, int], str] | None = None,
    pad: Callable[[int, int], bool] | None = None,
) -> list[dict]:
    """Table rows for ``value_grid``: cell (r, k) shows ``m[r, k]``; ``pad`` cells show 0 (zero padding)."""
    out = []
    for r in rr:
        cells = []
        for k in cc:
            is_pad = pad(r, k) if pad else not (0 <= r < m.shape[0] and 0 <= k < m.shape[1])
            v = 0.0 if is_pad else float(m[r, k])
            c = 'pad' if is_pad else (cls(r, k) if cls else '')
            cell = {'t': num(v, digits), 'c': c}
            if not is_pad:
                cell |= {'r': r, 'k': k}
            cells.append(cell)
        out.append({'label': str(r), 'cells': cells})
    return out


def size_formula(n_in: int, k: int, pad: int, stride: int, n_out: int) -> None:
    """Output size of a convolution or pooling layer: the general formula, what each symbol is, and the numbers."""
    st.markdown(f'**{T.SIZE_TITLE}**')
    st.latex(r'W_\text{output} = \left\lfloor \frac{W_\text{input} + 2P - K}{S} \right\rfloor + 1')
    legend(
        [
            (r'$W_\text{input}$', T.LG_W_IN.format(w=n_in)),
            ('$P$', T.LG_P.format(p=pad)),
            ('$K$', T.LG_K.format(k=k)),
            ('$S$', T.LG_S.format(s=stride)),
            (r'$\lfloor\;\rfloor$', T.LG_FLOOR),
        ]
    )
    top = n_in + 2 * pad - k
    st.latex(
        rf'\begin{{aligned}}W_\text{{output}} &= \left\lfloor \frac{{{n_in} + 2\cdot{pad} - {k}}}{{{stride}}} '
        rf'\right\rfloor + 1 = \left\lfloor \frac{{{top}}}{{{stride}}} \right\rfloor + 1\\'
        rf'&= \lfloor {tex(top / stride, 1 if top % stride else 0)} \rfloor + 1 = {top // stride} + 1 = {n_out}'
        rf'\end{{aligned}}'
    )
    st.markdown(T.SIZE_RESULT.format(n=n_out))


def player_text(step: dict[str, str], **subs) -> dict[str, str]:
    """The texts of an animated step: the shared buttons (``T.PLAYER``) plus ``step``, with each ``{NAME}`` in ``subs``
    filled in. Lower-case ``{names}`` are left for the browser, which fills them at each position."""
    out = {}
    for name, value in (T.PLAYER | step).items():
        for k, v in subs.items():
            value = value.replace('{' + k + '}', str(v))
        out[name] = value
    return out
