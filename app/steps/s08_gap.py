"""Step 8: global average pooling, 512 maps of 7x7 to 512 numbers; one channel's cells added up one by one."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import text_id as T
from components import slide_player
from steps import Ctx
from steps._net import channel, network, pick, player_text, scale_note, to_u8
from ui import formulas, get_pos, legend, num, tex

SPEED_5 = 2  # index of 5 positions per second: 49 cells take ten seconds


def render(ctx: Ctx) -> None:
    st.header(T.S8_TITLE, anchor='langkah-8', divider='gray')
    net = network(ctx)
    if net is None:
        return
    _, tr, geo = net
    last = tr.blocks[-1]
    g = geo[f's{last.stage}b{last.index}']
    fmap, gap = last.out, tr.gap
    n_ch, n = fmap.shape[0], fmap.shape[1]
    y, x = get_pos(ctx.recipe.input_size)
    i, j = g.index(y), g.index(x)

    c = channel('ch_s8', n_ch, int(gap.argmax()), note=T.CH_NOTE_GAP.format(n=n_ch))
    m = fmap[c]
    lo, hi = float(gap.min()), float(gap.max())
    slide_player(
        's8_play',
        op='mean',
        inp=m,
        front_img=to_u8(m),
        in_ch=n_ch,
        front=c,
        out_values=np.array([gap[c]], np.float32),
        out_ch=n_ch,
        channel=c,
        start=i * n + j,
        jump_in=g.jump,
        jump_out=g.jump,
        mean_grey=(float(gap[c]) - lo) / (hi - lo) if hi > lo else 0.0,
        default_speed=SPEED_5,
        text=player_text(T.S8_PLAYER, NCH=n_ch, S=n, C=c, N=n * n),
        on_pick=pick('s8_play', 1),
    )
    scale_note([(T.MAP_IN.format(c=c), m), (T.MAP_GAP.format(n=n_ch), gap)])

    st.markdown(f'**{T.S8_BARS.format(n=n_ch)}**')
    df = pd.DataFrame({'k': np.arange(n_ch), 'v': gap, 'sel': np.arange(n_ch) == c})
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X('k:Q', title=T.S8_AX_CH, scale=alt.Scale(domain=[0, n_ch - 1])),
            y=alt.Y('v:Q', title=T.S8_AX_VAL),
            color=alt.condition('datum.sel', alt.value('#ff6b6b'), alt.value('#74c0fc')),
            tooltip=[alt.Tooltip('k:Q', title=T.S8_AX_CH), alt.Tooltip('v:Q', title=T.S8_AX_VAL, format='.4f')],
        )
        .properties(height=200)
    )
    st.altair_chart(chart, width='stretch')

    total = float(m.sum(dtype=np.float64))
    with formulas(T.S8_FORMULA.format(c=c), 's8_formula'):
        st.latex(r'\text{GAP}_c = \frac{1}{H\cdot W} \sum_{y=0}^{H-1} \sum_{x=0}^{W-1} \text{feature map}_c(x, y)')
        legend(
            [
                (r'$\text{GAP}_c$', T.LG8_GAP),
                ('$c$', T.LG_C.format(c=c)),
                (r'$\text{feature map}_c(x, y)$', T.LG8_FMAP.format(c=c)),
                ('$H, W$', T.LG8_HW.format(h=n, w=fmap.shape[2], n=n * fmap.shape[2])),
                (r'$\sum$', T.LG8_SUM.format(n=n * fmap.shape[2], t=num(total, 3))),
            ]
        )
        st.markdown(T.SUBST)
        st.latex(
            rf'\text{{GAP}}_{{{c}}} = \frac{{1}}{{{n}\cdot{fmap.shape[2]}}}\cdot {tex(total, 3)} '
            rf'= \frac{{{tex(total, 3)}}}{{{n * fmap.shape[2]}}} = {tex(float(gap[c]), 4)}'
        )
        st.markdown(T.S8_RESULT.format(c=c, g=num(float(gap[c]), 4), n=n_ch))
