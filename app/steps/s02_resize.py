"""Step 2: resize to the model's input size (2.1) and the training-only augmentation (2.2)."""

from __future__ import annotations

import numpy as np
import streamlit as st

import text_id as T
from components import image_tiles, pixel_grid, trigger_value, value_grid
from sim.augment import examples
from sim.resize import output_index, pixel_detail
from steps import Ctx
from thesis_final.data.transforms import pad_to_square
from ui import formulas, get_pos, legend, num, set_pos, tex, window

SEL = '#ff6b6b'
AREA = '#4dabf7'
N_AUG = 7  # plus the image without augmentation: two rows of four


@st.cache_data(show_spinner=False, max_entries=16)
def _examples(img: np.ndarray, steps: tuple, seed: int):
    return examples(img, [dict(s) for s in steps], seed, N_AUG)


def _pick_out() -> None:
    p = trigger_value('s2_out', 'picked')
    if p:
        set_pos(p['y'], p['x'])


def _pick_area() -> None:
    p = trigger_value('s2_area', 'picked')
    if p:
        set_pos(p['r'], p['k'])


def _make_pick_src(src_shape: tuple[int, int], size: int):
    def _pick() -> None:
        p = trigger_value('s2_src', 'picked')
        if p:
            set_pos(output_index(p['y'], src_shape[0], size), output_index(p['x'], src_shape[1], size))

    return _pick


def render(ctx: Ctx) -> None:
    st.header(T.S2_TITLE, anchor='langkah-2', divider='gray')
    _resize(ctx)
    _augment(ctx)


# ------------------------------------------------------------------ 2.1 resize


def _resize(ctx: Ctx) -> None:
    st.subheader(T.S21_TITLE, anchor='langkah-2-1')
    rec = ctx.recipe
    size = rec.input_size
    src = pad_to_square(ctx.roi) if rec.resize_mode == 'pad_square' else ctx.roi
    out = ctx.roi_in
    sh, sw = src.shape
    y, x = get_pos(size)
    d = pixel_detail(src, out, x, y)

    # the 5x5 area around the selected output pixel, and the source pixels it reads
    r0, r1 = window(y, 2, size)
    c0, c1 = window(x, 2, size)
    det = [pixel_detail(src, out, xx, yy) for yy in range(r0, r1) for xx in range(c0, c1)]
    sy0, sy1 = min(v.y.s0 for v in det), max(v.y.s1 for v in det)
    sx0, sx1 = min(v.x.s0 for v in det), max(v.x.s1 for v in det)

    left, right = st.columns(2, gap='large')
    with left:
        st.markdown(f'**{T.S2_SRC_IMG.format(w=sw, h=sh)}**')
        pixel_grid(
            's2_src',
            src,
            -(-440 // max(sh, sw)),
            T.S2_SRC_IMG.format(w=sw, h=sh),
            overlays=[
                {'x': sx0, 'y': sy0, 'w': sx1 - sx0 + 1, 'h': sy1 - sy0 + 1, 'color': AREA, 'lw': 2},
                {'x': d.x.s0, 'y': d.y.s0, 'w': d.x.s1 - d.x.s0 + 1, 'h': d.y.s1 - d.y.s0 + 1, 'color': SEL, 'lw': 2},
            ],
            on_pick=_make_pick_src(src.shape, size),
            hint=T.PICK_IMG_HINT,
        )
    with right:
        st.markdown(f'**{T.S2_OUT_IMG.format(s=size)}**')
        pixel_grid(
            's2_out',
            out,
            -(-440 // size),
            T.S2_OUT_IMG.format(s=size),
            overlays=[
                {'x': c0, 'y': r0, 'w': c1 - c0, 'h': r1 - r0, 'color': AREA, 'lw': 2},
                {'x': x, 'y': y, 'w': 1, 'h': 1, 'color': SEL, 'lw': 2},
            ],
            on_pick=_pick_out,
            hint=T.PICK_IMG_HINT,
        )
    left, right = st.columns(2, gap='large')
    with left:
        sel = {(d.y.s0, d.x.s0), (d.y.s0, d.x.s1), (d.y.s1, d.x.s0), (d.y.s1, d.x.s1)}
        rows = [
            {
                'label': str(yy),
                'cells': [
                    {'t': str(int(src[yy, xx])), 'c': 'sel' if (yy, xx) in sel else 'used'}
                    for xx in range(sx0, sx1 + 1)
                ],
            }
            for yy in range(sy0, sy1 + 1)
        ]
        value_grid('s2_area_src', [str(xx) for xx in range(sx0, sx1 + 1)], rows, caption=T.S2_AREA_SRC, corner='y \\ x')
    with right:
        rows = [
            {
                'label': str(yy),
                'cells': [
                    {'t': str(int(out[yy, xx])), 'c': 'sel' if (yy, xx) == (y, x) else '', 'r': yy, 'k': xx}
                    for xx in range(c0, c1)
                ],
            }
            for yy in range(r0, r1)
        ]
        cols = [str(xx) for xx in range(c0, c1)]
        value_grid('s2_area', cols, rows, caption=T.S2_AREA_OUT, corner='y \\ x', on_pick=_pick_area)
    with formulas(T.S2_FORMULA.format(x=d.x.out, y=d.y.out), 's2_formula'):
        _formula(d, sw, sh, size)


def _formula(d, sw: int, sh: int, size: int) -> None:
    ax, ay = d.x, d.y
    q = d.src
    st.latex(T.S2_GENERAL_TEX)
    legend(
        [
            ('$x, y$', T.LG2_XY.format(x=ax.out, y=ay.out, s=size)),
            (r'$W_\text{asli}, H_\text{asli}$', T.LG2_WH_SRC.format(w=sw, h=sh)),
            (r'$W_\text{hasil}, H_\text{hasil}$', T.LG2_WH_OUT.format(s=size)),
            ('$0{,}5$', T.LG2_HALF),
            (r'$x_\text{asli}, y_\text{asli}$', T.LG2_SRC),
            ('$x_0, x_1, y_0, y_1$', T.LG2_NEIGH),
            ('$a_x, a_y$', T.LG2_A),
            ('$I$', T.LG2_I),
            ("$I'$", T.LG2_I_OUT),
        ]
    )
    st.markdown(T.SUBST)
    half = '0{,}5'
    for name, axis, n in (('x', ax, sw), ('y', ay, sh)):
        st.latex(
            rf'{name}_{{\text{{{T.S2_SRC_SHORT}}}}} = ({axis.out} + {half})\cdot\tfrac{{{n}}}{{{size}}} - {half}'
            rf' = {tex(axis.f, 4)}'
        )
    if ax.clamped or ay.clamped:
        st.caption(T.S2_CLAMPED)
    st.markdown(
        T.S2_AXIS_WEIGHTS.format(
            f=num(ax.f, 4), a=num(ax.a, 4), s0=ax.s0, s1=ax.s1, w0=num(1 - ax.a, 4),
            g=num(ay.f, 4), b=num(ay.a, 4), t0=ay.s0, t1=ay.s1, v0=num(1 - ay.a, 4),
        )
    )  # fmt: skip
    cells = (
        (ax.s0, ay.s0, q[0], 1 - ax.a, 1 - ay.a),
        (ax.s1, ay.s0, q[1], ax.a, 1 - ay.a),
        (ax.s0, ay.s1, q[2], 1 - ax.a, ay.a),
        (ax.s1, ay.s1, q[3], ax.a, ay.a),
    )
    rows = [f'| {T.S2_W_PIXEL} | {T.S2_W_VALUE} | {T.S2_W_WEIGHT} | {T.S2_W_PART} |', '|---|---:|---:|---:|']
    for px, py, v, cw, rw in cells:
        w = cw * rw
        rows.append(
            f'| ({px}, {py}) | {v} | {num(cw, 4)} × {num(rw, 4)} = **{num(100 * w, 1)}%** '
            f'| {v} × {num(w, 4)} = {num(v * w, 2)} |'
        )
    rows.append(f'| **{T.S2_W_TOTAL}** | | **100%** | **{num(d.ideal_real, 2)}** |')
    st.markdown('\n'.join(rows))
    st.markdown(T.S2_RESULT.format(r=num(d.ideal_real, 2), v=d.ideal))


# ------------------------------------------------------------------ 2.2 augmentation


def _describe(name: str, p: dict[str, float]) -> str:
    if name in ('ShiftScaleRotate', 'Affine') and p:
        sx, sy = p['scale_x'], p['scale_y']
        scale = num(sx, 2) if abs(sx - sy) < 0.005 else f'{num(sx, 2)} / {num(sy, 2)}'
        return T.AUG_DO['ShiftScaleRotate'].format(
            rot=num(p['rotate'], 1), scale=scale, dx=num(p['dx'], 0), dy=num(p['dy'], 0)
        )
    if name == 'RandomBrightnessContrast' and p:
        beta = num(p['beta'], 0)
        return T.AUG_DO[name].format(alpha=num(p['alpha'], 2), beta=beta if p['beta'] < 0 else f'+{beta}')
    if name == 'RandomGamma' and p:
        return T.AUG_DO[name].format(gamma=num(p['gamma'], 2))
    if name == 'GaussianBlur' and p:
        return T.AUG_DO[name].format(sigma=num(p['sigma'], 2)) if p['sigma'] > 0 else T.AUG_BLUR_NONE
    return name


def _augment(ctx: Ctx) -> None:
    st.subheader(T.S22_TITLE, anchor='langkah-2-2')
    rec = ctx.recipe
    if not rec.augment_steps:
        st.markdown(T.AUG_NONE.format(name=rec.augment_name))
        return
    seed = st.session_state.setdefault('aug_seed', 0)
    exs = _examples(ctx.roi_in, tuple(tuple(sorted(s.items())) for s in rec.augment_steps), seed)
    tiles = [(ctx.roi_in, T.AUG_ORIGINAL, [T.AUG_ORIGINAL])] + [
        (e.image, f'{T.AUG_EXAMPLE} {i + 1}', [_describe(n, p) for n, p in e.applied] or [T.AUG_NOTHING])
        for i, e in enumerate(exs)
    ]
    image_tiles('s2_aug', tiles)
    if st.button(T.AUG_REROLL, icon=':material/casino:'):
        st.session_state['aug_seed'] = seed + 1
        st.rerun()
