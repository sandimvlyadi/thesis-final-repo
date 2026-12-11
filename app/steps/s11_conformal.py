"""Step 11: the conformal range: APS scores against the per-grade thresholds from calibration."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import text_id as T
from steps import Ctx
from steps._out import Out, calibration_scores, outputs
from ui import formulas, legend, num


def _source(out: Out, c: int) -> str:
    cal = out.cal
    src = cal.q_source[c]
    if src == 'class':
        return T.S11_SRC_CLASS.format(g=out.classes[c], n=cal.n_cal[c])
    members = next((g for g in cal.groups if c in g), list(range(len(out.classes))))
    n = sum(cal.n_cal[m] for m in members)
    if src == 'group':
        return T.S11_SRC_GROUP.format(gs='{' + ', '.join(str(out.classes[m]) for m in members) + '}', n=n)
    return T.S11_SRC_ALL.format(n=sum(cal.n_cal))


def _members(out: Out, c: int) -> list[int]:
    """Classes whose calibration scores set the threshold of class ``c``."""
    src = out.cal.q_source[c]
    if src == 'class':
        return [c]
    if src == 'group':
        return next((g for g in out.cal.groups if c in g), list(range(len(out.classes))))
    return list(range(len(out.classes)))


def _q(v: float) -> str:
    return '∞' if v == float('inf') else num(v, 4)


def render(ctx: Ctx) -> None:
    st.header(T.S11_TITLE, anchor='langkah-11', divider='gray')
    out = outputs(ctx)
    if out is None:
        return
    cal = out.cal
    cover = round(100 * (1 - cal.alpha))
    st.markdown(T.S11_INTRO.format(c=cover, a=num(cal.alpha, 2)))
    _aps(out)
    _thresholds(ctx, out)
    _membership(out)

    with formulas(T.S11_FORMULA, 's11_formula'):
        st.latex(
            r's_k = \sum_{j\,:\,p_j > p_k} p_j \;+\; p_k'
            r'\qquad q = \text{nilai ke-}\lceil (n + 1)(1 - \alpha) \rceil\text{ terkecil}'
            r'\qquad k \in \text{set} \iff s_k \le q_k'
        )
        legend(
            [
                ('$s_k$', T.LG11_S),
                ('$p_k, p_j$', T.LG11_P),
                ('$q_k$', T.LG11_Q.format(n=sum(cal.n_cal), a=num(cal.alpha, 2))),
                ('$n$', T.LG11_N),
                (r'$\alpha$', T.LG11_A.format(a=num(cal.alpha, 2), c=cover)),
                ('set', T.LG11_SET),
                ('range', T.LG11_RANGE),
            ]
        )
        if cal.grouping == 'dgcp':
            st.markdown(T.LG11_DGCP.format(m=cal.min_class_n))


def _aps(out: Out) -> None:
    """A: the APS score of every grade, as the probability collected until that grade is taken."""
    me = out.me
    st.markdown(f'**{T.S11_A}**')
    st.markdown(T.S11_A_HOW)
    order = sorted(range(len(out.classes)), key=lambda c: -me.p[c])  # the order aps_scores uses
    lines = [f'| {T.S11_A_RANK} | {T.S9_GRADE} | {T.S11_COL_P} | {T.S11_A_SUM} |', '|---:|---|---:|---|']
    prev = None
    for r, c in enumerate(order, 1):
        s = me.scores[c]
        calc = num(s, 4) if prev is None else f'{num(prev, 4)} + {num(me.p[c], 4)} = **{num(s, 4)}**'
        if prev is None:
            calc = f'**{calc}**'
        lines.append(f'| {r} | {out.grade(c)} | {num(me.p[c], 4)} | {calc} |')
        prev = s
    st.markdown('\n'.join(lines))
    st.caption(T.S11_A_NOTE)


def _thresholds(ctx: Ctx, out: Out) -> None:
    """B: each threshold from the calibration joints, recomputed; shown only when it reproduces the stored one."""
    cal = out.cal
    st.markdown(f'**{T.S11_B}**')
    w = ctx.run.weights_run
    cs = calibration_scores(str(w), ctx.seed, cal.T, cal.alpha) if w else None
    groups: dict[tuple[int, ...], list[int]] = {}  # members -> classes using that threshold
    for c in range(len(out.classes)):
        groups.setdefault(tuple(_members(out, c)), []).append(c)
    if cs is None or any(cs.q(list(m)) != cal.q[cs_[0]] for m, cs_ in groups.items()):
        st.markdown(T.S11_SRC.format(s=', '.join(dict.fromkeys(_source(out, c) for c in range(len(out.classes))))))
        return
    st.markdown(T.S11_B_HOW.format(n=len(cs.scores), c=round(100 * (1 - cal.alpha)), a=num(1 - cal.alpha, 2)))
    cols = st.columns(len(groups), gap='medium')
    rows = []
    for col, (mem, users) in zip(cols, groups.items(), strict=True):
        vals, q = cs.of(list(mem)), cal.q[users[0]]
        n, rank = len(vals), cs.rank(len(vals))
        name = _source(out, users[0])
        df = pd.DataFrame({'s': vals, 'side': [T.S11_B_UNDER if v <= q else T.S11_B_OVER for v in vals]})
        hist = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X('s:Q', bin=alt.Bin(step=0.025, extent=[0, 1]), title=T.S11_B_AX_S),
                y=alt.Y('count():Q', title=T.S11_B_AX_N),
                color=alt.Color(
                    'side:N',
                    scale=alt.Scale(domain=[T.S11_B_UNDER, T.S11_B_OVER], range=['#4dabf7', '#495057']),
                    legend=None,
                ),
            )
        )
        layers = [hist]
        if q != float('inf'):
            layers.append(alt.Chart(pd.DataFrame({'q': [q]})).mark_rule(color='#fcc419', strokeWidth=2).encode(x='q:Q'))
        with col:
            st.markdown(f'**{name}**')
            st.altair_chart(alt.layer(*layers).properties(height=200), width='stretch')
            if q == float('inf'):
                st.caption(T.S11_B_INF.format(n=n, r=rank))
            else:
                k = sum(v <= q for v in vals)
                st.caption(T.S11_B_CAP.format(n=n, r=rank, q=_q(q), k=k, pc=num(100 * k / n, 1)))
        grades = ', '.join(str(out.classes[c]) for c in users)
        rows.append(f'| {grades} | {name} | {n} | ⌈({n} + 1) × {num(1 - cal.alpha, 2)}⌉ = {rank} | **{_q(q)}** |')
    st.markdown(
        '\n'.join([f'| {T.S9_GRADE} | {T.S11_B_SRC} | n | {T.S11_B_RANK} | q |', '|---|---|---:|---|---:|', *rows])
    )
    if cal.grouping == 'dgcp':
        st.caption(T.LG11_DGCP.format(m=cal.min_class_n))


def _membership(out: Out) -> None:
    """C: a grade enters the set when its APS score is at most its threshold; the top-1 grade always does."""
    me, cal = out.me, out.cal
    k_all = range(len(out.classes))
    st.markdown(f'**{T.S11_C}**')
    df = pd.DataFrame(
        [
            {
                'grade': out.grade(c),
                's': me.scores[c],
                'q': min(cal.q[c], 1.0),
                'set': T.S11_LEG_IN if me.in_set[c] else T.S11_LEG_OUT,
            }
            for c in k_all
        ]
    )
    base = alt.Chart(df).encode(x=alt.X('grade:N', title=None, sort=None))
    bars = base.mark_bar(size=34).encode(
        y=alt.Y('s:Q', title=T.S11_AX_S, scale=alt.Scale(domain=[0, 1.05])),
        color=alt.Color(
            'set:N',
            scale=alt.Scale(domain=[T.S11_LEG_IN, T.S11_LEG_OUT], range=['#4dabf7', '#495057']),
            legend=alt.Legend(title=None, orient='top'),
        ),
        tooltip=[
            alt.Tooltip('grade:N'),
            alt.Tooltip('s:Q', title=T.S11_COL_S, format='.4f'),
            alt.Tooltip('q:Q', title=T.S11_COL_Q, format='.4f'),
        ],
    )
    ticks = base.mark_tick(color='#fcc419', thickness=3, size=46).encode(y='q:Q')
    st.altair_chart((bars + ticks).properties(height=300), width='stretch')
    st.caption(T.S11_C_CHART)

    lines = [
        f'| {T.S9_GRADE} | {T.S11_COL_S} | {T.S11_COL_Q} | {T.S11_C_CMP} | {T.S11_COL_IN} |',
        '|---|---:|---:|---|---|',
    ]
    for c in sorted(k_all, key=lambda c: -me.p[c]):
        s, q = me.scores[c], cal.q[c]
        under = s <= q + cal.tol
        cmp = f'{num(s, 4)} {"≤" if under else ">"} {_q(q)}'
        if under:
            verdict = T.S11_YES
        elif c == me.top1:
            verdict = T.S11_TOP1
        else:
            verdict = T.S11_NO
        lines.append(f'| {out.grade(c)} | {num(s, 4)} | {_q(q)} | {cmp} | {verdict} |')
    st.markdown('\n'.join(lines))
    st.caption(T.S11_C_NOTE.format(c=round(100 * (1 - cal.alpha))))
    members = [c for c in k_all if me.in_set[c]]
    st.markdown(
        T.S11_SET.format(
            s=', '.join(str(out.classes[c]) for c in members), lo=out.classes[me.lo], hi=out.classes[me.hi]
        )
    )
    filled = [c for c in range(me.lo, me.hi + 1) if not me.in_set[c]]
    if filled:
        st.markdown(T.S11_FILLED.format(gs=', '.join(str(out.classes[c]) for c in filled)))
    st.markdown(T.S11_COVERAGE.format(a=num(cal.alpha, 2), c=round(100 * (1 - cal.alpha))))
