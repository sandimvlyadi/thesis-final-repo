"""Step 12: the final result of the selected joint, and of every joint of the hand."""

from __future__ import annotations

import streamlit as st

import text_id as T
from components import clicked_value, hand_view
from steps import Ctx
from steps._out import outputs, seed_result
from ui import num


def _on_click() -> None:
    picked = clicked_value('hand_result')
    if picked:
        st.session_state['sel_joint'] = picked


def render(ctx: Ctx) -> None:
    st.header(T.S12_TITLE, anchor='langkah-12', divider='gray')
    out = outputs(ctx)
    if out is None:
        return
    g = out.classes
    rng = {}
    for j in ctx.s.joints:
        if j in ctx.hand.joints:
            rng[j] = out.joint(ctx.hand.case, j)

    def span(o) -> str:
        return str(g[o.lo]) if o.lo == o.hi else f'{g[o.lo]}–{g[o.hi]}'

    left, right = st.columns([3, 2], gap='large')
    with left:
        if ctx.hand_img is not None:
            boxes = []
            for jn, e in ctx.hand.joints.items():
                o = rng.get(jn)
                tone = 'neutral' if o is None else ('blue' if o.lo == o.hi else 'yellow')
                text = '' if o is None else str(g[o.top1])  # the widget prefixes the joint name
                boxes.append(
                    {'joint': jn, 'x': e.bbox[0], 'y': e.bbox[1], 'w': e.bbox[2], 'h': e.bbox[3], 'tone': tone,
                     'text': text}
                )  # fmt: skip
            hand_view('hand_result', ctx.hand_img, boxes, ctx.joint, on_click=_on_click)
        st.caption(T.S12_LEGEND)

    with right:
        me = out.me
        c = st.columns(3)
        c[0].metric(T.S12_PRED, g[me.top1])
        c[1].metric(T.S12_RANGE, f'[{g[me.lo]}, {g[me.hi]}]')
        if me.label is not None and ctx.show_labels:
            c[2].metric(T.S12_LABEL, g[me.label])
            if me.label == me.top1:
                st.markdown(T.S12_SAME)
            elif me.lo <= me.label <= me.hi:
                st.markdown(T.S12_INSIDE)
            else:
                st.markdown(T.S12_OUTSIDE)

        st.markdown(f'**{T.S12_SEEDS}**')
        lines = [f'| Seed | {T.S12_PRED} | {T.S12_PROB} | {T.S12_RANGE} |', '|---:|---:|---:|---:|']
        for sd in ctx.run.seeds:
            o = me if sd == ctx.seed else seed_result(ctx, sd)
            if o is None:
                continue
            row = [str(sd), str(g[o.top1]), num(o.p[o.top1], 4), f'[{g[o.lo]}, {g[o.hi]}]']
            if sd == ctx.seed:
                row = [f'**{v}**' for v in row]
            lines.append('| ' + ' | '.join(row) + ' |')
        st.markdown('\n'.join(lines))
        st.caption(T.S12_SEEDS_NOTE.format(n=len(ctx.run.seeds), s=ctx.seed))

    st.markdown(f'**{T.S12_HAND}**')
    labels = ctx.show_labels
    head = [T.S12_COL_JOINT, T.S12_PRED, T.S12_RANGE] + ([T.S12_LABEL] if labels else [])
    lines = ['| ' + ' | '.join(head) + ' |', '|---' + '|---:' * (len(head) - 1) + '|']
    tot_p = tot_l = 0
    for jn, o in rng.items():
        if o is None:
            continue
        row = [jn, str(g[o.top1]), span(o)] + (['' if o.label is None else str(g[o.label])] if labels else [])
        tot_p += g[o.top1]
        tot_l += 0 if o.label is None else g[o.label]
        if jn == ctx.joint:
            row = [f'**{v}**' for v in row]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.append(f'| {T.S12_TOTAL} | {tot_p} | |' + (f' {tot_l} |' if labels else ''))
    st.markdown('\n'.join(lines))
