"""Expert validation: the list of hands, and the blind scoring of one hand (phase 1)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import text_val as T
from components import clicked_value, hand_view, roi_view
from ui import fmt_date, grey, settings, split_index
from validation import web
from validation.store import Store

S = settings()
F = web.files(S)
if not F.ready:
    st.error(T.NOT_READY.format(d=S.validation_dir))
    st.stop()
DB: Store = web.store(str(F.db))
DOC = web.priority(str(F.priority))
MO = web.model_outputs(str(F.model))
USER = web.current_user(S, DB)
if USER is None:
    st.warning(T.NO_LOGIN)
    st.stop()
SID = web.session_id()
PATIENTS = split_index(str(S.be_root), web.SPLIT, S.joints)
ROWS = web.hand_rows(DOC, PATIENTS)
BY_CASE = {r.case: r for r in ROWS}
SCORE_OPTIONS = [0, 1, 2, 3, 4, 5]


# ------------------------------------------------------------------ list of hands


def _open_selected() -> None:
    sel = st.session_state['v_table'].selection.rows
    shown = st.session_state.get('v_shown', [])
    if sel and sel[0] < len(shown):
        st.query_params['hand'] = shown[sel[0]]


def list_page() -> None:
    st.title(T.LIST_TITLE)
    st.caption(T.LIST_INTRO)
    mine = {h['case_name']: h for h in DB.hands(USER['id'])}
    p1 = [r for r in ROWS if r.tier == 'P1']
    done = sum(mine.get(r.case, {}).get('status') == 'done' for r in p1)
    st.metric(T.TARGET, T.TARGET_VALUE.format(done=done, total=len(p1)))
    st.progress(done / len(p1) if p1 else 0.0)

    which = st.segmented_control(
        T.FILTER,
        list(T.FILTERS),
        format_func=T.FILTERS.get,
        default='all',
        key='v_filter',
        label_visibility='collapsed',
    )
    rows = [r for r in ROWS if which in (None, 'all') or r.tier == which]
    st.session_state['v_shown'] = [r.case for r in rows]
    table = pd.DataFrame(
        {
            T.COL_TIER: [T.TIER_NAMES[r.tier] for r in rows],
            T.COL_PATIENT: [r.patient for r in rows],
            T.COL_VISIT: [fmt_date(r.date) for r in rows],
            T.COL_SIDE: [T.SIDES[r.side] for r in rows],
            T.COL_STATUS: [T.STATUS[mine.get(r.case, {}).get('status')] for r in rows],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width='stretch',
        height=min(620, 38 + 35 * len(rows)),
        on_select=_open_selected,
        selection_mode='single-row',
        key='v_table',
    )


# ------------------------------------------------------------------ one hand


def _back() -> None:
    st.query_params.clear()
    for k in ('v_opened', 'v_hid', 'v_joint', 'v_table'):
        st.session_state.pop(k, None)


def _select(hid: int, joint: str) -> None:
    if st.session_state.get('v_joint') != joint:
        st.session_state['v_joint'] = joint
        DB.log(USER['id'], 'open_joint', hid, 1, joint, session=SID)


def _keys(hid: int, joint: str) -> tuple[str, str, str]:
    """Widget keys of the joint's score, "not gradable" box and confidence."""
    return f'v_s1_{hid}_{joint}', f'v_u1_{hid}_{joint}', f'v_c1_{hid}_{joint}'


def _save(hid: int, joint: str, changed: str = '') -> None:
    """Store the joint's three phase-1 widgets; a score clears "not gradable" and the other way round."""
    ks, ku, kc = _keys(hid, joint)
    if changed == 'score' and st.session_state.get(ks) is not None:
        st.session_state[ku] = False
    if changed == 'ungradable' and st.session_state.get(ku):
        st.session_state[ks] = None
    ungradable = bool(st.session_state.get(ku))
    score = None if ungradable else st.session_state.get(ks)
    DB.set_phase1(hid, joint, score, ungradable, st.session_state.get(kc), session=SID)


def _answered(row: dict | None) -> bool:
    return row is not None and (row['score'] is not None or bool(row['ungradable']))


@st.dialog(T.CONFIRM_TITLE)
def _confirm(hid: int, case: str, order: list[str]) -> None:
    st.write(T.CONFIRM_TEXT)
    yes, no = st.columns(2)
    if yes.button(T.CONFIRM_YES, type='primary', width='stretch'):
        DB.submit_phase1(hid, order, {j: MO.snapshot(case, j) for j in order}, session=SID)
        st.rerun()
    if no.button(T.CONFIRM_NO, width='stretch'):
        st.rerun()


def phase1(hid: int, row: web.HandRow) -> None:
    hand = PATIENTS[row.patient].visits[row.visit].hands[row.side]
    order = [j for j in T.JOINT_NAMES if j in hand.joints]
    scores = DB.phase1(hid)
    joint = st.session_state.get('v_joint')
    if joint not in order:
        joint = next((j for j in order if not _answered(scores.get(j))), order[0])
        _select(hid, joint)

    st.markdown(f'**{T.PHASE1}** · {T.PHASE1_INTRO}')
    left, mid, right = st.columns([4, 4, 3], gap='medium')
    with left:
        boxes = []
        for j in order:
            e, sc = hand.joints[j], scores.get(j)
            text = None
            if _answered(sc):
                text = '–' if sc['ungradable'] else str(sc['score'])
            x, y, w, h = e.bbox
            boxes.append(
                {'joint': j, 'x': x, 'y': y, 'w': w, 'h': h, 'tone': 'green' if text else 'neutral', 'text': text}
            )

        def on_click() -> None:
            picked = clicked_value('v_hand')
            if picked:
                _select(hid, picked)

        hand_view('v_hand', grey(str(hand.hand_path)), boxes, joint, on_click=on_click, max_height=560)
        st.caption(T.HAND_HINT)

    i = order.index(joint)
    with mid:
        roi_view('v_roi', grey(str(hand.joints[joint].roi_path)), f'ROI {joint}', size=440)
        st.caption(T.ROI_TOOLS)

    with right:
        st.markdown(f'#### {joint} · {T.JOINT_NAMES[joint]}')
        st.caption(T.JOINT_OF.format(i=i + 1, n=len(order)))

        ks, ku, kc = _keys(hid, joint)
        sc = scores.get(joint)
        if ks not in st.session_state:
            st.session_state[ks] = sc['score'] if sc else None
            st.session_state[ku] = bool(sc['ungradable']) if sc else False
            st.session_state[kc] = sc['confidence'] if sc else None
        st.segmented_control(T.SCORE, SCORE_OPTIONS, key=ks, on_change=_save, args=(hid, joint, 'score'))
        st.checkbox(T.UNGRADABLE, key=ku, on_change=_save, args=(hid, joint, 'ungradable'))
        st.segmented_control(
            T.CONFIDENCE,
            list(T.CONFIDENCE_NAMES),
            format_func=T.CONFIDENCE_NAMES.get,
            key=kc,
            on_change=_save,
            args=(hid, joint),
        )
        prev_col, next_col = st.columns(2)
        prev_col.button(
            T.PREV,
            icon=':material/arrow_back:',
            width='stretch',
            disabled=i == 0,
            on_click=_select,
            args=(hid, order[max(i - 1, 0)]),
        )
        later = order[i + 1 :] + order[:i]
        nxt = next((j for j in later if not _answered(scores.get(j))), order[(i + 1) % len(order)])
        next_col.button(
            T.NEXT, icon=':material/arrow_forward:', type='primary', width='stretch', on_click=_select, args=(hid, nxt)
        )
        with st.expander(T.GRADES_TITLE):
            st.markdown(T.GRADES_TEXT)

    st.divider()
    n_done = sum(_answered(scores.get(j)) for j in order)
    st.progress(n_done / len(order), text=T.PROGRESS.format(n=n_done, total=len(order)))
    if st.button(
        T.SUBMIT,
        type='primary',
        icon=':material/lock:',
        disabled=n_done < len(order),
        help=T.SUBMIT_HELP,
    ):
        _confirm(hid, row.case, order)


def hand_page(row: web.HandRow) -> None:
    st.button(T.BACK, icon=':material/arrow_back:', on_click=_back)
    if st.session_state.get('v_opened') != row.case:
        ctx = web.context_id(DB, DOC, MO)
        hid = DB.start_hand(USER['id'], row.case, row.patient, row.visit, row.side, row.tier, ctx, session=SID)
        st.session_state.update(v_opened=row.case, v_hid=hid)
        st.session_state.pop('v_joint', None)
    hid = st.session_state['v_hid']
    h = DB.hand(hid)
    title = T.HAND_TITLE.format(p=row.patient, d=fmt_date(row.date), s=T.SIDES[row.side].lower())
    st.markdown(f'### {title} · {T.TIER_NAMES[row.tier]}')
    if h['status'] == 'phase1':
        phase1(hid, row)
    else:
        st.success(T.SUBMITTED, icon=':material/lock:')
        st.info(T.PHASE2_PENDING)


# ------------------------------------------------------------------ page

if S.dev_user:
    st.caption(T.DEV_USER_NOTE.format(u=S.dev_user))
case = st.query_params.get('hand')
if case in BY_CASE:
    hand_page(BY_CASE[case])
else:
    list_page()
st.divider()
st.caption(
    'Citra: RAM-H1200 v1 (CC BY-NC-SA 4.0), hanya untuk riset non-komersial. '
    '[Sumber dataset](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1).'
)
