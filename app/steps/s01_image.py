"""Step 1: the image that is used: the whole hand on the left, the joint ROI and its intensities on the right."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import text_id as T
from components import clicked_value, hand_view, pixel_grid
from steps import Ctx
from ui import num


def _on_hand_click() -> None:
    picked = clicked_value('hand_view')
    if picked:
        st.session_state['sel_joint'] = picked


def render(ctx: Ctx) -> None:
    st.header(T.S1_TITLE.format(f=ctx.hand.hand_path.name), anchor='langkah-1', divider='gray')
    roi, hand_img = ctx.roi, ctx.hand_img

    left, right = st.columns([3, 2], gap='large')
    with left:
        if hand_img is None:
            st.warning(T.S1_NO_HAND)
        else:
            boxes = [
                {'joint': j.joint, 'x': j.bbox[0], 'y': j.bbox[1], 'w': j.bbox[2], 'h': j.bbox[3], 'tone': 'neutral'}
                for j in ctx.hand.joints.values()
            ]
            hand_view('hand_view', hand_img, boxes, ctx.joint, on_click=_on_hand_click)
            st.caption(T.S1_HINT)
    with right:
        st.markdown(f'**{T.S1_ROI.format(f=ctx.entry.roi_path.name, w=roi.shape[1], h=roi.shape[0])}**')
        # integer scale rounded up; the canvas then shrinks to the column width
        pixel_grid('roi_pixels', roi, -(-420 // max(roi.shape)), f'ROI {ctx.joint}')

        st.markdown(f'**{T.S1_STATS}**')
        c = st.columns(4)
        c[0].metric(T.LBL_MIN, int(roi.min()))
        c[1].metric(T.LBL_MAX, int(roi.max()))
        c[2].metric(T.LBL_MEAN, num(roi.mean()))
        c[3].metric(T.LBL_STD, num(roi.std()))
        hist = pd.DataFrame({'nilai': np.arange(256), 'jumlah': np.bincount(roi.ravel(), minlength=256)})
        st.altair_chart(
            alt.Chart(hist, title=T.S1_HIST)
            .mark_bar(color='#868e96')
            .encode(
                x=alt.X('nilai:Q', scale=alt.Scale(domain=[0, 255]), title=T.AX_PIXEL_VALUE),
                y=alt.Y('jumlah:Q', title=T.AX_PIXEL_COUNT),
                tooltip=[
                    alt.Tooltip('nilai:Q', title=T.AX_PIXEL_VALUE),
                    alt.Tooltip('jumlah:Q', title=T.AX_PIXEL_COUNT),
                ],
            )
            .properties(height=200),
            width='stretch',
        )
