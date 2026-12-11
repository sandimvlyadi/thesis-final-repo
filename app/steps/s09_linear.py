"""Step 9: the linear layer, 512 GAP values to one logit per grade, with class activation maps."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

import text_id as T
from components import image_tiles
from steps import Ctx
from steps._net import network
from steps._out import outputs
from ui import formulas, legend, num, tex

TOP = 8  # channels listed one by one in the contribution table
GRADE_KEY = 'sel_grade'


def _cams(fmap: np.ndarray, w: np.ndarray, b: np.ndarray, roi: np.ndarray) -> list[np.ndarray]:
    """One colour overlay per grade: sum_c w[k, c] * fmap[c] + b[k], blocky (nearest) at the input size, all grades on
    one colour scale."""
    cams = np.einsum('kc,chw->khw', w, fmap) + b[:, None, None]
    lo, hi = float(cams.min()), float(cams.max())
    size = roi.shape[0]
    base = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    out = []
    for cam in cams:
        u8 = np.zeros(cam.shape, np.uint8) if hi <= lo else np.round((cam - lo) / (hi - lo) * 255).astype(np.uint8)
        big = cv2.resize(u8, (size, size), interpolation=cv2.INTER_NEAREST)
        out.append(cv2.addWeighted(base, 0.55, cv2.applyColorMap(big, cv2.COLORMAP_JET), 0.45, 0))
    return out


def render(ctx: Ctx) -> None:
    st.header(T.S9_TITLE, anchor='langkah-9', divider='gray')
    net = network(ctx)
    out = outputs(ctx) if net is not None else None
    if net is None or out is None:
        return
    model, tr, _ = net
    w = model.fc.weight.detach().cpu().numpy().astype(np.float64)  # [K, 512]
    b = model.fc.bias.detach().cpu().numpy().astype(np.float64)
    gap = tr.gap.astype(np.float64)
    k_all = range(len(out.classes))
    if st.session_state.get(GRADE_KEY) not in k_all:
        st.session_state[GRADE_KEY] = out.me.top1

    k = st.radio(T.S9_GRADE, list(k_all), key=GRADE_KEY, format_func=out.grade, horizontal=True)
    g = out.classes[k]
    st.markdown(f'**{T.S9_CAM}**')
    cams = _cams(tr.blocks[-1].out.astype(np.float64), w, b, ctx.roi_in)
    tiles = [
        (img, out.grade(c), [t.format(g=out.classes[c], z=num(float(tr.logits[c]), 4)) for t in T.S9_CAM_TIP])
        for c, img in enumerate(cams)
    ]
    image_tiles('s9_cam', tiles, cols=len(tiles))
    st.caption(T.S9_CAM_NOTE)

    n = gap.size
    prod = gap * w[k]
    top = np.argsort(-np.abs(prod))[:TOP]
    rest = float(prod.sum() - prod[top].sum())
    left, right = st.columns(2, gap='large')
    with left:
        st.markdown(T.S9_CONTRIB.format(n=TOP))
        lines = [
            f'| {T.S9_COL_CH} | {T.S9_COL_GAP} | {T.S9_COL_W} | {T.S9_COL_PROD} |',
            '|---:|---:|---:|---:|',
        ]
        lines += [f'| {c} | {num(gap[c], 4)} | {num(w[k, c], 4)} | {num(prod[c], 4)} |' for c in top]
        lines += [
            f'| {T.S9_REST.format(n=n - TOP)} | | | {num(rest, 4)} |',
            f'| {T.S9_BIAS} | | | {num(b[k], 4)} |',
            f'| {T.S9_TOTAL} | | | **{num(prod.sum() + b[k], 4)}** |',
        ]
        st.markdown('\n'.join(lines))
    with right:
        st.markdown(f'**{T.S9_ALL}**')
        lines = [f'| {T.S9_GRADE} | {T.S9_COL_CPU} | {T.S9_COL_OFF} |', '|---|---:|---:|']
        for c in k_all:
            cpu, off = num(float(tr.logits[c]), 4), num(float(out.me.logits[c]), 4)
            if c == k:
                cpu, off = f'**{cpu}**', f'**{off}**'
            lines.append(f'| {out.grade(c)} | {cpu} | {off} |')
        st.markdown('\n'.join(lines))
        st.caption(T.S9_OFFICIAL)

    with formulas(T.S9_FORMULA.format(g=g), 's9_formula'):
        st.latex(rf'z_k = \sum_{{c=0}}^{{{n - 1}}} \text{{GAP}}_c \cdot W_{{k,c}} + b_k')
        legend(
            [
                ('$z_k$', T.LG9_Z),
                ('$k$', T.LG9_K.format(g=g, gs=', '.join(str(v) for v in out.classes))),
                (r'$\text{GAP}_c$', T.LG9_GAP.format(n=n)),
                ('$W_{k,c}$', T.LG9_W.format(k=len(out.classes), n=n)),
                ('$b_k$', T.LG9_B.format(b=num(b[k], 4))),
            ]
        )
        st.markdown(T.SUBST)
        parts = [f'({tex(float(prod[c]), 4)})' for c in top] + [f'({tex(rest, 4)})', f'({tex(float(b[k]), 4)})']
        rows = [' + '.join(parts[i : i + 4]) for i in range(0, len(parts), 4)]
        st.latex(
            rf'\begin{{aligned}}z_{{\text{{grade {g}}}}} &= {rows[0]}\\'
            + r'\\'.join(rf'&\quad + {r}' for r in rows[1:])
            + rf' = {tex(float(prod.sum() + b[k]), 4)}\end{{aligned}}'
        )
