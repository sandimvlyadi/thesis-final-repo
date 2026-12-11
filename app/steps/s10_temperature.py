"""Step 10: temperature scaling of the official logits, softmax(z / T)."""

from __future__ import annotations

import math

import altair as alt
import pandas as pd
import streamlit as st

import text_id as T
from steps import Ctx
from steps._out import outputs, temperature_search
from ui import formulas, legend, num, tex


def render(ctx: Ctx) -> None:
    st.header(T.S10_TITLE, anchor='langkah-10', divider='gray')
    out = outputs(ctx)
    if out is None:
        return
    me, t = out.me, out.cal.T
    st.markdown(T.S10_INTRO)
    z = [float(v) for v in me.logits]
    e = [math.exp(v / t) for v in z]
    total = sum(e)

    st.markdown(f'**{T.S10_CHART}**')
    s1, st_ = T.S10_SERIES_1, T.S10_SERIES_T.format(t=num(t, 1))
    df = pd.DataFrame(
        [{'grade': out.grade(c), 'seri': s1, 'p': me.p1[c]} for c in range(len(z))]
        + [{'grade': out.grade(c), 'seri': st_, 'p': me.p[c]} for c in range(len(z))]
    )
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X('grade:N', title=None, sort=None),
            xOffset=alt.XOffset('seri:N', sort=[s1, st_]),
            y=alt.Y('p:Q', title=T.S10_AX_P, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                'seri:N',
                sort=[s1, st_],
                scale=alt.Scale(range=['#868e96', '#ff6b6b']),
                legend=alt.Legend(title=None, orient='top'),
            ),
            tooltip=[alt.Tooltip('grade:N'), alt.Tooltip('seri:N', title=' '), alt.Tooltip('p:Q', format='.4f')],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width='stretch')

    lines = [
        f'| {T.S9_GRADE} | {T.S10_COL_Z} | {T.S10_COL_ZT} | {T.S10_COL_EXP} | {T.S10_COL_P} | {T.S10_COL_P1} |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for c in range(len(z)):
        row = [out.grade(c), num(z[c], 4), num(z[c] / t, 4), num(e[c], 4), num(me.p[c], 4), num(me.p1[c], 4)]
        if c == me.top1:
            row = [f'**{v}**' for v in row]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.append(f'| {T.S10_SUM} | | | {num(total, 4)} | {num(sum(me.p), 4)} | {num(sum(me.p1), 4)} |')
    st.markdown('\n'.join(lines))
    k = me.top1
    st.markdown(T.S10_RESULT.format(g=out.classes[k], p=num(me.p[k], 4)))

    _why_t(ctx, out, t)

    with formulas(T.S10_FORMULA, 's10_formula'):
        st.latex(r'p_k = \frac{\exp(z_k / T)}{\sum_j \exp(z_j / T)}')
        tg = out.cal.t_grid
        t_why = (
            T.LG10_T_GRID.format(n=len(tg), lo=num(min(tg), 1), hi=num(max(tg), 1), m=out.cal.n_tune)
            if tg
            else T.LG10_T_PLAIN
        )
        legend(
            [
                ('$p_k$', T.LG10_P),
                ('$z_k$', T.LG10_Z),
                ('$T$', T.LG10_T.format(t=num(t, 2), seed=ctx.seed, why=t_why)),
                ('$j$', T.LG10_J.format(n=len(z))),
                (r'$\exp$', T.LG10_EXP),
            ]
        )
        st.markdown(T.SUBST)
        st.latex(
            rf'p_{{\text{{grade {out.classes[k]}}}}} = \frac{{\exp({tex(z[k], 4)} / {tex(t, 2)})}}{{{tex(total, 4)}}}'
            rf' = \frac{{{tex(e[k], 4)}}}{{{tex(total, 4)}}} = {tex(me.p[k], 4)}'
        )


def _pct(v: float) -> str:
    return num(100 * v, 1)


def _why_t(ctx: Ctx, out, t: float) -> None:
    """How calibration chose T, recomputed from the validation logits; shown only when it reproduces T."""
    w, grid = ctx.run.weights_run, out.cal.t_grid
    res = temperature_search(str(w), ctx.seed, tuple(grid), t) if w else None
    if not res:
        return
    rows = res.rows
    best = min(rows, key=lambda r: r.nll)  # first minimum, as in fit_temperature
    one = next((r for r in rows if abs(r.t - 1.0) < 1e-9), None)
    if abs(best.t - t) > 1e-9 or one is None:
        return
    tt = num(t, 1)
    st.markdown(f'**{T.S10_WHY_TITLE.format(t=tt)}**')
    mood = T.S10_OVER if one.conf > one.acc else T.S10_UNDER
    st.markdown(T.S10_WHY.format(c1=_pct(one.conf), a=_pct(one.acc), mood=mood, t=tt, ct=_pct(best.conf)))
    with formulas(T.S10_SEARCH.format(n=len(rows)), 's10_search'):
        st.markdown(
            T.S10_HOW.format(
                pt=res.p_tune,
                nt=res.n_tune,
                pc=res.p_cal,
                nc=res.n_cal,
                n=len(rows),
                lo=num(min(grid), 1),
                hi=num(max(grid), 1),
                t=tt,
            )
        )
        df = pd.DataFrame([{'T': r.t, 'NLL': r.nll, 'pilih': abs(r.t - t) < 1e-9} for r in rows])
        line = (
            alt.Chart(df)
            .mark_line(color='#74c0fc', point=True)
            .encode(
                x=alt.X('T:Q', title='T'),
                y=alt.Y('NLL:Q', title='NLL', scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip('T:Q', format='.1f'), alt.Tooltip('NLL:Q', format='.4f')],
            )
        )
        dot = alt.Chart(df[df['pilih']]).mark_point(color='#ff6b6b', size=160, filled=True).encode(x='T:Q', y='NLL:Q')
        st.altair_chart((line + dot).properties(height=260), width='stretch')

        st.markdown(f'**{T.S10_CAND}**')
        lines = [f'| T | NLL | {T.S10_COL_CONF} | {T.S10_COL_ACC} |', '|---:|---:|---:|---:|']
        for r in rows:
            row = [num(r.t, 1), num(r.nll, 4), f'{_pct(r.conf)} %', f'{_pct(r.acc)} %']
            if abs(r.t - t) < 1e-9:
                row = [f'**{v}**' for v in row]
            lines.append('| ' + ' | '.join(row) + ' |')
        st.markdown('\n'.join(lines))
        st.markdown(f'**{T.S10_EX}**')
        lines = [
            f'| | {T.S10_EX_N} | {T.S10_EX_LOSS.format(t=1)} | {T.S10_EX_LOSS.format(t=tt)} |',
            '|---|---:|---:|---:|',
        ]
        for name, g in ((T.S10_EX_RIGHT, res.right), (T.S10_EX_WRONG, res.wrong)):
            arrow = '↑' if g.loss_t > g.loss1 else '↓'
            lines.append(f'| {name} | {g.n} | {num(g.loss1 / g.n, 3)} | {num(g.loss_t / g.n, 3)} {arrow} |')
        lines.append(f'| **{T.S10_EX_ALL}** | {res.n_tune} | **{num(one.nll, 4)}** | **{num(best.nll, 4)}** |')
        st.markdown('\n'.join(lines))
        st.caption(T.S10_EX_NOTE.format(t=tt))

        st.latex(
            r'\mathrm{NLL}(T) = -\frac{1}{N} \sum_{i=1}^{N} \ln p_{i,\,y_i}(T)'
            r'\qquad p_{i,\,k}(T) = \frac{\exp(z_{i,k} / T)}{\sum_j \exp(z_{i,j} / T)}'
        )
        legend(
            [
                (r'$\mathrm{NLL}(T)$', T.LG10S_NLL),
                ('$N$', T.LG10S_N.format(n=res.n_tune, p=res.p_tune)),
                ('$i$', T.LG10S_I),
                ('$y_i$', T.LG10S_Y),
                (r'$p_{i,\,y_i}(T)$', T.LG10S_P),
                ('$z_{i,k}$', T.LG10S_Z),
                ('$T$', T.LG10S_T.format(n=len(rows), lo=num(min(grid), 1), hi=num(max(grid), 1))),
                (r'$\ln$', T.LG10S_LN),
            ]
        )
        st.markdown(T.SUBST)
        st.latex(
            rf'\mathrm{{NLL}}({tex(t, 1)}) = \frac{{{tex(res.loss_sum, 4)}}}{{{res.n_tune}}} = {tex(best.nll, 4)}'
            rf'\qquad \mathrm{{NLL}}(1) = {tex(one.nll, 4)}'
        )
        st.markdown(T.S10_NLL)
