"""Step 7: the 16 residual blocks (layer1-layer4); one block at a time, one of its two 3x3 convs played position by
position, followed by BatchNorm, the shortcut and ReLU at the cell."""

from __future__ import annotations

import streamlit as st

import text_id as T
from components import slide_player
from sim.forward import conv_window
from steps import Ctx
from steps._net import channel, network, pick, player_text, position, scale_note, to_u8
from ui import formulas, get_pos, legend, num, tex

BLOCK_KEY = 'sel_block'
CONV_KEY = 's7_conv'


def render(ctx: Ctx) -> None:
    st.header(T.S7_TITLE, anchor='langkah-7', divider='gray')
    net = network(ctx)
    if net is None:
        return
    model, tr, geo = net
    blocks = tr.blocks
    if st.session_state.get(BLOCK_KEY) not in range(len(blocks)):
        st.session_state[BLOCK_KEY] = 0

    def label(n: int) -> str:
        b = blocks[n]
        return T.S7_BLOCK_FMT.format(s=b.stage, b=b.index + 1, c=b.out.shape[0], h=b.out.shape[1], w=b.out.shape[2])

    y, x = get_pos(ctx.recipe.input_size)
    top_left, top_right = st.columns([3, 2], gap='large')
    with top_left:
        bi = st.selectbox(T.S7_BLOCK, range(len(blocks)), key=BLOCK_KEY, format_func=label)
    with top_right:
        which = st.radio(
            T.S7_CONV_PICK,
            ['a', 'b'],
            key=CONV_KEY,
            horizontal=True,
            format_func={'a': T.S7_CONV_A, 'b': T.S7_CONV_B}.get,
        )
    b = blocks[bi]
    blk = getattr(model, f'layer{b.stage}')[b.index]
    g = geo[f's{b.stage}b{b.index}']
    g_prev = geo['pool'] if bi == 0 else geo[f's{blocks[bi - 1].stage}b{blocks[bi - 1].index}']
    n_ch, n = b.out.shape[0], b.out.shape[1]
    c = channel(f'ch_s7_{bi}', n_ch, int(b.out.mean(axis=(1, 2)).argmax()), note=T.CH_NOTE_BLOCK.format(n=n_ch))
    i, j = g.index(y), g.index(x)

    if which == 'a':
        conv, inp, jump_in = blk.conv1, b.inp, g_prev.jump
        src = T.LG7_SRC_POOL if bi == 0 else T.LG7_SRC_PREV.format(lbl=label(bi - 1))
        maps = [b.conv1, b.bn1, b.relu1]
        after = T.S7_AFTER_A
    else:
        conv, inp, jump_in = blk.conv2, b.relu1, g.jump
        src = T.S7_SRC_INNER
        maps = [b.conv2, b.bn2, b.shortcut, b.total, b.out]
        after = T.S7_AFTER_B
    wt = conv.weight.detach().cpu().numpy()[c]  # [C_in, 3, 3]
    k, stride, pad = conv.kernel_size[0], conv.stride[0], conv.padding[0]
    contrib = (conv_window(inp, wt[None], i, j, stride, pad) * wt).sum(axis=(1, 2))
    front = int(abs(contrib).argmax())
    chain = [
        (name, m[c], n_ == len(maps) - 1) for n_, (name, m) in enumerate(zip(T.S7_CHAIN[which], maps, strict=True))
    ]
    final = maps[-1][c]
    slide_player(
        f's7_play_{which}',
        op='conv',
        inp=inp,
        front_img=to_u8(inp[front]),
        front=front,
        out_values=maps[0][c],
        out_img=to_u8(final),
        weights=wt,
        chain=chain,
        k=k,
        stride=stride,
        pad=pad,
        out_ch=n_ch,
        channel=c,
        start=i * n + j,
        jump_in=jump_in,
        jump_out=g.jump,
        text=player_text(
            T.S7_PLAYER,
            AB=which,
            NIN=inp.shape[0],
            S=inp.shape[1],
            SRC=src,
            F=front,
            C=c,
            K=k,
            NCH=n_ch,
            O=n,
            AFTER=after,
        ),
        on_pick=pick(f's7_play_{which}', 1),
    )
    scale_note([(T.MAP_IN.format(c=front), inp[front]), (T.MAP_OUT.format(c=c), final)])

    c_in = b.inp.shape[0]
    at = (c, i, j)
    rows = [
        (T.S7_CONV.format(st=T.S7_STRIDE if b.stride == 2 else '', n=f'{c_in * 9:,}'.replace(',', '.')), b.conv1),
        (T.S7_BN, b.bn1),
        (T.S7_RELU, b.relu1),
        (T.S7_CONV.format(st='', n=f'{n_ch * 9:,}'.replace(',', '.')), b.conv2),
        (T.S7_FX, b.bn2),
        (T.S7_DOWN.format(n=c_in) if blk.downsample is not None else T.S7_ID, b.shortcut),
        (T.S7_SUM, b.total),
        (T.S7_OUT_ROW, b.out),
    ]
    with formulas(T.S7_TABLE.format(x=j, y=i, c=c), 's7_formula'):
        left, right = st.columns(2, gap='large')
        with left:
            pos_items = position(g, y, x)
            st.latex(
                r'\begin{aligned}'
                r"z_c(x, y) &= \sum_{c'=0}^{C_\text{in}-1} \sum_{u=0}^{2} \sum_{v=0}^{2} w_{c,c'}(u, v)\\"
                r"&\qquad \cdot\, \text{input}_{c'}(S\cdot x - 1 + v,\; S\cdot y - 1 + u)\\[4pt]"
                r'\text{output} &= \max\bigl(0,\; F(x) + \text{shortcut}(x)\bigr)'
                r'\end{aligned}'
            )
            src_prev = T.LG7_SRC_POOL if bi == 0 else T.LG7_SRC_PREV.format(lbl=label(bi - 1))
            legend(
                [
                    ('$c$', T.LG_C.format(c=c)),
                    ('$x, y$', T.LG_XY.format(x=j, y=i)),
                    *pos_items,
                    (r'$C_\text{in}$', T.LG7_CIN.format(n=c_in)),
                    ("$c'$", T.LG7_CPRIME.format(last=c_in - 1)),
                    ("$w_{c,c'}(u, v)$", T.LG7_W),
                    (r"$\text{input}_{c'}(\cdot)$", T.LG7_IN.format(src=src_prev)),
                    ('$S$', T.LG7_S.format(s=b.stride)),
                    ('$F(x)$', T.LG7_F),
                    (r'$\text{shortcut}(x)$', T.LG7_SHORT_DOWN if blk.downsample is not None else T.LG7_SHORT_ID),
                    ('BatchNorm, ReLU', T.LG7_BN),
                ]
            )
        with right:
            lines = [f'| {T.S7_COL_STEP} | {T.S7_COL_VALUE} |', '|---|---:|']
            lines += [f'| {name} | {num(float(m[at]), 4)} |' for name, m in rows]
            st.markdown('\n'.join(lines))
            fx, sx, tot, out = (float(m[at]) for m in (b.bn2, b.shortcut, b.total, b.out))
            st.markdown(T.SUBST)
            st.latex(
                rf'\begin{{aligned}}'
                rf'\text{{output}} &= \max\bigl(0,\; {tex(fx, 4)} + ({tex(sx, 4)})\bigr)\\'
                rf'&= \max(0,\; {tex(tot, 4)}) = {tex(out, 4)}'
                rf'\end{{aligned}}'
            )
