"""Step 4: the first convolution (7x7 filters, stride 2), played position by position."""

from __future__ import annotations

import numpy as np
import streamlit as st

import text_id as T
from components import slide_player
from sim.forward import conv_window
from steps import Ctx
from steps._net import STEM_CHANNEL, channel, network, pick, player_text, position, scale_note, size_formula, to_u8
from ui import formulas, get_pos, legend, num, tex


def render(ctx: Ctx) -> None:
    st.header(T.S4_TITLE, anchor='langkah-4', divider='gray')
    net = network(ctx)
    if net is None:
        return
    model, tr, geo = net
    g = geo['conv1']
    conv = model.conv1
    w = conv.weight.detach().cpu().numpy()  # [C_out, C_in, k, k]
    k, stride, pad = conv.kernel_size[0], conv.stride[0], conv.padding[0]
    size = ctx.recipe.input_size
    y, x = get_pos(size)
    i, j = g.index(y), g.index(x)
    n_ch, n_out = w.shape[0], tr.conv1.shape[1]

    c = channel(
        STEM_CHANNEL[0], n_ch, int(tr.relu1.mean(axis=(1, 2)).argmax()), STEM_CHANNEL, T.CH_NOTE_STEM.format(n=n_ch)
    )
    slide_player(
        's4_play',
        op='conv',
        inp=tr.x,
        front_img=ctx.roi_in,
        out_values=tr.conv1[c],
        out_img=to_u8(tr.conv1[c]),
        weights=w[c],
        k=k,
        stride=stride,
        pad=pad,
        out_ch=n_ch,
        channel=c,
        start=i * n_out + j,
        jump_in=1,
        jump_out=g.jump,
        text=player_text(T.S4_PLAYER, S=size, P=pad, PS=size + 2 * pad, NCH=n_ch, O=n_out, C=c, K=k),
        on_pick=pick('s4_play', 1),
    )
    scale_note([(T.MAP_OUT.format(c=c), tr.conv1[c])], raw=T.MAP_RAW_IN)

    y0, x0 = i * stride - pad, j * stride - pad
    win = conv_window(tr.x, w, i, j, stride, pad)  # [C_in, k, k], zeros where padded
    prod = (win * w[c]).sum(axis=0)  # summed over input channels (one for these models)
    row_sums = prod.sum(axis=1, dtype=np.float64)
    z = float(tr.conv1[c, i, j])
    bias = conv.bias is not None
    b_c = float(conv.bias.detach()[c]) if bias else 0.0

    with formulas(T.S4_FORMULA.format(x=j, y=i, c=c), 's4_formula'):
        left, right = st.columns(2, gap='large')
        with left:
            pos_items = position(g, y, x)
            st.latex(
                r'z_c(x, y) = \sum_{u=0}^{K-1} \sum_{v=0}^{K-1} w_c(u, v)\cdot \text{input}(S\cdot x - P + v,\; '
                r'S\cdot y - P + u)' + (r' + b_c' if bias else '')
            )
            items = [
                ('$z_c(x, y)$', T.LG4_Z),
                ('$c$', T.LG_C.format(c=c)),
                ('$x, y$', T.LG_XY.format(x=j, y=i)),
                *pos_items,
                ('$u, v$', T.LG4_UV.format(k1=k - 1)),
                ('$w_c(u, v)$', T.LG4_W),
                (r'$\text{input}(\cdot)$', T.LG4_IN),
                ('$K$', T.LG_K.format(k=k)),
                ('$S$', T.LG_S.format(s=stride)),
                ('$P$', T.LG_P.format(p=pad)),
            ]
            if bias:
                items.append(('$b_c$', T.LG4_B.format(b=num(b_c, 4))))
            legend(items)
            st.markdown(T.SUBST)
            st.latex(
                rf'S\cdot x - P = {stride}\cdot{j} - {pad} = {x0} \qquad '
                rf'S\cdot y - P = {stride}\cdot{i} - {pad} = {y0}'
            )
            st.latex(
                rf'z_{{{c}}}({j}, {i}) = \sum_{{u=0}}^{{{k - 1}}} \sum_{{v=0}}^{{{k - 1}}} '
                rf'w_{{{c}}}(u, v)\cdot \text{{input}}({x0} + v,\; {y0} + u)' + (rf' + ({tex(b_c, 4)})' if bias else '')
            )
            st.markdown(T.S4_ROWS)
            parts = [f'({tex(float(v), 4)})' for v in row_sums] + ([f'({tex(b_c, 4)})'] if bias else [])
            half = (len(parts) + 1) // 2
            st.latex(
                rf'\begin{{aligned}}z_{{{c}}}({j}, {i}) &= {" + ".join(parts[:half])}\\'
                rf'&\quad + {" + ".join(parts[half:])} = {tex(z, 4)}\end{{aligned}}'
            )
            st.markdown(
                T.S4_RESULT.format(n=k * k * w.shape[1], z=num(z, 4), c=c) + ('' if bias else ' ' + T.S4_NO_BIAS)
            )
        with right:
            size_formula(size, k, pad, stride, n_out)
