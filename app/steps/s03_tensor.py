"""Step 3: the uint8 image becomes the model's float32 input tensor."""

from __future__ import annotations

import numpy as np
import streamlit as st

import text_id as T
from components import pixel_grid, trigger_value, value_grid
from steps import Ctx
from thesis_final.data.transforms import to_tensor
from ui import formulas, get_pos, legend, num, set_pos, span, tex

AREA = 10  # rows and columns of numbers shown around the selected position


@st.cache_data(show_spinner=False, max_entries=16)
def input_tensor(img: np.ndarray, in_channels: int, normalize: str) -> np.ndarray:
    """``[1, C, H, W]`` float32, exactly as the pipeline builds it (``to_tensor`` plus the batch axis)."""
    return to_tensor(img, in_channels, normalize).numpy()[None]


def _pick(key: str):
    def _cb() -> None:
        p = trigger_value(key, 'picked')
        if p:
            set_pos(p.get('y', p.get('r')), p.get('x', p.get('k')))

    return _cb


def render(ctx: Ctx) -> None:
    st.header(T.S3_TITLE, anchor='langkah-3', divider='gray')
    rec = ctx.recipe
    img = ctx.roi_in
    x_in = input_tensor(img, rec.in_channels, rec.normalize)
    size = img.shape[0]
    y, x = get_pos(size)
    t = x_in[0, 0]

    r0, r1 = span(y, AREA, size)
    c0, c1 = span(x, AREA, size)
    cols = [str(xx) for xx in range(c0, c1)]

    def cells(yy: int, value, tip=None) -> list[dict]:
        out = []
        for xx in range(c0, c1):
            cell = {'t': value(yy, xx), 'c': 'sel' if (yy, xx) == (y, x) else '', 'r': yy, 'k': xx}
            if tip:
                cell['tip'] = tip(yy, xx)
            out.append(cell)
        return out

    left, right = st.columns(2, gap='large')
    with left:
        st.markdown(f'**{T.S3_IMG}**')
        pixel_grid(
            's3_img',
            img,
            -(-440 // size),
            T.S3_IMG,
            overlays=[
                {'x': c0, 'y': r0, 'w': c1 - c0, 'h': r1 - r0, 'color': '#4dabf7', 'lw': 2},
                {'x': x, 'y': y, 'w': 1, 'h': 1, 'color': '#ff6b6b', 'lw': 2},
            ],
            on_pick=_pick('s3_img'),
            hint=T.PICK_IMG_HINT,
        )
    with right:
        st.markdown(f'**{T.S3_STATS}**')
        c = st.columns(2)
        c[0].metric(T.LBL_MIN, num(float(x_in.min()), 4))
        c[1].metric(T.LBL_MAX, num(float(x_in.max()), 4))
        c = st.columns(2)
        c[0].metric(T.LBL_MEAN, num(float(x_in.mean()), 4))
        c[1].metric(T.LBL_STD, num(float(x_in.std()), 4))

    left, right = st.columns(2, gap='large')
    with left:
        rows = [{'label': str(yy), 'cells': cells(yy, lambda a, b: str(int(img[a, b])))} for yy in range(r0, r1)]
        value_grid('s3_u8', cols, rows, caption=T.S3_U8, corner='y \\ x', on_pick=_pick('s3_u8'), compact=True)
    with right:
        rows = [
            {
                'label': str(yy),
                'cells': cells(
                    yy, lambda a, b: num(float(t[a, b]), 4), tip=lambda a, b: repr(float(np.float32(t[a, b])))
                ),
            }
            for yy in range(r0, r1)
        ]
        value_grid('s3_f32', cols, rows, caption=T.S3_F32, corner='y \\ x', on_pick=_pick('s3_f32'), compact=True)

    if rec.normalize != 'none':  # the formula below is the /255 of normalize: none (every run so far)
        return
    v, xv = int(img[y, x]), float(t[y, x])
    with formulas(T.S3_FORMULA.format(x=x, y=y), 's3_formula'):
        st.latex(r"x(x, y) = \frac{I'(x, y)}{255}")
        legend(
            [
                ('$x(x, y)$', T.LG3_X),
                ("$I'(x, y)$", T.LG3_I.format(v=v)),
                ('$255$', T.LG3_255),
            ]
        )
        st.markdown(T.SUBST)
        st.latex(rf'x({x}, {y}) = \frac{{{v}}}{{255}} = {tex(xv, 4)}')
        st.markdown(T.S3_RESULT.format(x=num(xv, 4)))
