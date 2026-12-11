"""Step 6: 3x3 max pooling with stride 2, played position by position."""

from __future__ import annotations

import numpy as np
import streamlit as st

import text_id as T
from components import slide_player
from steps import Ctx
from steps._net import STEM_CHANNEL, channel, network, pick, player_text, position, scale_note, size_formula, to_u8
from ui import formulas, get_pos, legend, num, tex


def _int(v) -> int:
    return int(np.atleast_1d(v)[0])


def render(ctx: Ctx) -> None:
    st.header(T.S6_TITLE, anchor='langkah-6', divider='gray')
    net = network(ctx)
    if net is None:
        return
    model, tr, geo = net
    g_in, g = geo['conv1'], geo['pool']
    mp = model.maxpool
    k, stride, pad = _int(mp.kernel_size), _int(mp.stride), _int(mp.padding)
    y, x = get_pos(ctx.recipe.input_size)
    i, j = g.index(y), g.index(x)
    n_ch, n_in, n = tr.relu1.shape[0], tr.relu1.shape[1], tr.pool.shape[1]

    c = channel(
        STEM_CHANNEL[2], n_ch, int(tr.relu1.mean(axis=(1, 2)).argmax()), STEM_CHANNEL, T.CH_NOTE_STEM.format(n=n_ch)
    )
    m_in, m = tr.relu1[c], tr.pool[c]
    slide_player(
        's6_play',
        op='max',
        inp=m_in,
        front_img=to_u8(m_in),
        in_ch=n_ch,
        front=c,
        out_values=m,
        out_img=to_u8(m),
        k=k,
        stride=stride,
        pad=pad,
        out_ch=n_ch,
        channel=c,
        start=i * n + j,
        jump_in=g_in.jump,
        jump_out=g.jump,
        text=player_text(T.S6_PLAYER, S=n_in, P=pad, NCH=n_ch, O=n, C=c, K=k),
        on_pick=pick('s6_play', 1),
    )
    scale_note([(T.MAP_IN.format(c=c), m_in), (T.MAP_OUT.format(c=c), m)])

    # the window on the input map, clipped to the map (max pooling ignores the padding)
    wy0, wx0 = i * stride - pad, j * stride - pad
    ry = range(max(wy0, 0), min(wy0 + k, n_in))
    rx = range(max(wx0, 0), min(wx0 + k, n_in))
    win = m_in[ry.start : ry.stop, rx.start : rx.stop]
    p = float(m[i, j])

    with formulas(T.S6_FORMULA.format(x=j, y=i, c=c), 's6_formula'):
        left, right = st.columns(2, gap='large')
        with left:
            pos_items = position(g, y, x)
            st.latex(
                r'\text{output}(x, y) = \max_{0 \le u, v \le K-1} \text{input}(S\cdot x - P + v,\; S\cdot y - P + u)'
            )
            legend(
                [
                    (r'$\text{output}(x, y)$', T.LG6_OUT),
                    ('$x, y$', T.LG_XY.format(x=j, y=i)),
                    *pos_items,
                    ('$u, v$', T.LG4_UV.format(k1=k - 1)),
                    (r'$\text{input}(\cdot)$', T.LG6_IN.format(c=c)),
                    ('$K$', T.LG_K.format(k=k)),
                    ('$S$', T.LG_S.format(s=stride)),
                    ('$P$', T.LG6_P.format(p=pad)),
                ]
            )
            st.markdown(T.SUBST)
            st.latex(
                rf'S\cdot x - P = {stride}\cdot{j} - {pad} = {wx0} \qquad '
                rf'S\cdot y - P = {stride}\cdot{i} - {pad} = {wy0}'
            )
            st.latex(
                rf'\text{{output}}({j}, {i}) = \max_{{0 \le u, v \le {k - 1}}} \text{{input}}({wx0} + v,\; {wy0} + u)'
            )
            if len(ry) < k or len(rx) < k:
                st.markdown(T.S6_EDGE)
            grid = r'\\'.join(' & '.join(tex(float(v), 3) for v in row) for row in win)
            st.latex(rf'\max\begin{{pmatrix}}{grid}\end{{pmatrix}} = {tex(p, 3)}')
            st.markdown(T.S6_RESULT.format(n=win.size, p=num(p, 3)))
        with right:
            size_formula(n_in, k, pad, stride, n)
