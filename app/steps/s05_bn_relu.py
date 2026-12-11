"""Step 5: BatchNorm (inference mode) and ReLU after conv1, worked out at the selected cell."""

from __future__ import annotations

import streamlit as st

import text_id as T
from components import pixel_grid, value_grid
from steps import Ctx
from steps._net import AREA, STEM_CHANNEL, channel, network, pick, position, rows_of, scale_for, scale_note, to_u8
from ui import formulas, get_pos, legend, num, span, tex


def render(ctx: Ctx) -> None:
    st.header(T.S5_TITLE, anchor='langkah-5', divider='gray')
    net = network(ctx)
    if net is None:
        return
    model, tr, geo = net
    g = geo['conv1']
    bn = model.bn1
    y_in, x_in = get_pos(ctx.recipe.input_size)
    i, j = g.index(y_in), g.index(x_in)
    n = tr.conv1.shape[1]

    n_ch = tr.conv1.shape[0]
    c = channel(
        STEM_CHANNEL[1], n_ch, int(tr.relu1.mean(axis=(1, 2)).argmax()), STEM_CHANNEL, T.CH_NOTE_STEM.format(n=n_ch)
    )
    sel = [{'x': j, 'y': i, 'w': 1, 'h': 1, 'color': '#ff6b6b', 'lw': 2}]
    cols_img = st.columns(2, gap='large')
    for col, key, m, title in (
        (cols_img[0], 's5_before', tr.conv1[c], T.S5_BEFORE.format(c=c, s=n)),
        (cols_img[1], 's5_after', tr.relu1[c], T.S5_AFTER.format(c=c, s=n)),
    ):
        with col:
            st.markdown(f'**{title}**')
            pixel_grid(key, to_u8(m), scale_for(n), title, overlays=sel, on_pick=pick(key, g.jump),
                       hint=T.PICK_MAP_HINT, values=m)  # fmt: skip
    scale_note([(T.S5_BEFORE_SHORT, tr.conv1[c]), (T.S5_AFTER_SHORT, tr.relu1[c])])

    r0, r1 = span(i, AREA, n)
    c0, c1 = span(j, AREA, n)
    rr, cc = range(r0, r1), range(c0, c1)

    def cls(r: int, q: int) -> str:
        return 'sel' if (r, q) == (i, j) else ''

    def cls_after(r: int, q: int) -> str:
        return cls(r, q) or ('zero' if tr.relu1[c, r, q] == 0 else '')

    cols = [str(v) for v in cc]
    left, right = st.columns(2, gap='large')
    with left:
        value_grid('s5_t_before', cols, rows_of(tr.conv1[c], rr, cc, 4, cls=cls), caption=T.S5_T_BEFORE,
                   corner='y \\ x', on_pick=pick('s5_t_before', g.jump), compact=True)  # fmt: skip
    with right:
        value_grid('s5_t_after', cols, rows_of(tr.relu1[c], rr, cc, 3, cls=cls_after), caption=T.S5_T_AFTER,
                   corner='y \\ x', on_pick=pick('s5_t_after', g.jump), compact=True)  # fmt: skip

    z = float(tr.conv1[c, i, j])
    mu, var = float(bn.running_mean[c]), float(bn.running_var[c])
    gamma, beta, eps = float(bn.weight.detach()[c]), float(bn.bias.detach()[c]), float(bn.eps)
    yv = float(tr.bn1[c, i, j])
    a = float(tr.relu1[c, i, j])
    eps_tex = f'{eps:.10f}'.rstrip('0').replace('.', '{,}')
    mom = float(bn.momentum) if bn.momentum is not None else 0.1
    pretrained = str(ctx.recipe.cfg.backbone.pretrained)
    init = T.LG5_INIT_NONE if pretrained == 'none' else T.LG5_INIT_IMAGENET
    with formulas(T.S5_FORMULA.format(x=j, y=i, c=c), 's5_formula'):
        pos_items = position(g, y_in, x_in)
        st.latex(
            r't = \gamma_c\cdot\frac{z - \mu_c}{\sqrt{\sigma_c^2 + \varepsilon}} + \beta_c'
            r'\qquad a = \text{ReLU}(t) = \max(0,\; t)'
        )
        legend(
            [
                ('$c$', T.LG_C.format(c=c)),
                ('$x, y$', T.LG_XY.format(x=j, y=i)),
                *pos_items,
                ('$z$', T.LG5_Z.format(z=num(z, 4))),
                (
                    r'$\mu_c, \sigma_c^2$',
                    T.LG5_STATS.format(mu=num(mu, 4), var=num(var, 6), m=num(mom, 1), keep=num(1 - mom, 1)),
                ),
                (r'$\gamma_c, \beta_c$', T.LG5_AFFINE.format(g=num(gamma, 4), b=num(beta, 4), init=init)),
                (r'$\varepsilon$', T.LG5_EPS.format(e=eps_tex.replace('{,}', ','))),
                ('$t$', T.LG5_T),
                ('$a$', T.LG5_A),
            ]
        )
        st.markdown(T.SUBST)
        st.latex(
            rf'\begin{{aligned}}'
            rf't &= {tex(gamma, 4)}\cdot\frac{{{tex(z, 4)} - ({tex(mu, 4)})}}'
            rf'{{\sqrt{{{tex(var, 6)} + {eps_tex}}}}} + ({tex(beta, 4)}) = {tex(yv, 4)}\\'
            rf'a &= \max(0,\; {tex(yv, 4)}) = {tex(a, 4)}'
            rf'\end{{aligned}}'
        )
        st.markdown(T.S5_RESULT.format(a=num(a, 4)) + (' ' + T.S5_NEG if yv < 0 else ''))
