"""Expert validation: the list of hands, the blind scoring of one hand (phase 1) and its review with the model
(phase 2). Activity signals for the timing go to ``/api/activity`` (served by ``app/server.py``)."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

import text_val as T
from components import activity, clicked_value, hand_view, roi_view, tour, trigger_value
from ui import fmt_date, grey, settings, split_index
from validation import practice, view, web
from validation.activity import grant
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
if USER is None:  # the navigation shows this page only to a logged-in user
    st.stop()
DEMO = USER['role'] == 'demo'
if DEMO:  # demo accounts try the flow on a throw-away database (protocol: "Akses per peran")
    DB, USER = web.demo_store()
if USER['role'] == 'expert' and DB.profile(USER['id']) is None:
    st.warning(T.CONSENT_FIRST)
    st.stop()
SID = web.session_id()
PATIENTS = split_index(str(S.be_root), web.SPLIT, S.joints)
ROWS = web.hand_rows(DOC, PATIENTS)
PRACTICE_PATIENTS = split_index(str(S.be_root), practice.SPLIT, S.joints)
PRACTICE = web.practice_row(web.practice_doc(str(F.practice)), PRACTICE_PATIENTS)
MO_PRACTICE = web.model_outputs(str(F.practice_model))
BY_CASE = {r.case: r for r in ROWS} | {PRACTICE.case: PRACTICE}
SCORE_OPTIONS = [0, 1, 2, 3, 4, 5]
if 'v_token' not in st.session_state and not DEMO:
    st.session_state['v_token'] = grant(USER['id'], SID)
ACTIVITY_URL = '/api/activity'


def signals(hand_id: int | None = None, phase: int | None = None, joint: str | None = None) -> None:
    if DEMO:  # no timing for the demo flow
        return
    activity('v_activity', ACTIVITY_URL, st.session_state['v_token'], hand_id, phase, joint)


def outputs(row: web.HandRow):
    """The model outputs that cover the row's hand."""
    return MO_PRACTICE if row.tier == 'practice' else MO


def hand_of(row: web.HandRow):
    patients = PRACTICE_PATIENTS if row.tier == 'practice' else PATIENTS
    return patients[row.patient].visits[row.visit].hands[row.side]


def html(text: str) -> None:
    st.html(text)


# ------------------------------------------------------------------ first-use guide


def _guide_key(phase: int) -> str:
    return f'v_guide{phase}'


def replay_guide(phase: int) -> None:
    st.session_state[_guide_key(phase)] = f'{SID}-{phase}-{time.time():.3f}'


def guide(hid: int, phase: int) -> None:
    """Run the phase's guide the first time this account sees the phase, and whenever "Panduan" is pressed."""
    k = _guide_key(phase)
    if k not in st.session_state:
        st.session_state[k] = None if DB.has_event(USER['id'], 'tour_end', phase) else f'{SID}-{phase}-0'
    run = st.session_state[k]
    if run and st.session_state.get('v_guide_logged') != run:
        DB.log(USER['id'], 'tour_start', hid, phase, payload={'run': run}, session=SID)
        st.session_state['v_guide_logged'] = run

    def ended() -> None:
        v = trigger_value(f'v_tour{phase}', 'ended')
        if v and v.get('run') == st.session_state.get(k):
            DB.log(USER['id'], 'tour_end', hid, phase, payload=v, session=SID)
            st.session_state[k] = None

    steps = [{'target': a, 'title': b, 'text': c} for a, b, c in (T.TOUR1 if phase == 1 else T.TOUR2)]
    tour(f'v_tour{phase}', run, steps, T.GUIDE_BUTTONS, on_end=ended)


# ------------------------------------------------------------------ list of hands


STATUS_CSS = {
    'done': 'background-color: rgba(81, 207, 102, 0.28)',
    'phase1': 'background-color: rgba(252, 196, 25, 0.28)',
    'phase2': 'background-color: rgba(252, 196, 25, 0.28)',
}


def _open_selected() -> None:
    """A click on any cell opens that row's hand (single-cell selection: no checkbox column)."""
    cells = st.session_state['v_table'].selection.cells
    shown = st.session_state.get('v_shown', [])
    if cells and cells[0][0] < len(shown):
        st.query_params['hand'] = shown[cells[0][0]]


def _open(case: str) -> None:
    st.query_params['hand'] = case


def practice_card(status: str | None) -> None:
    with st.container(border=True):
        text, button = st.columns([5, 1], vertical_alignment='center')
        with text:
            st.markdown(f'**{T.PRACTICE_TITLE}** · {T.STATUS[status]}')
            st.caption(T.PRACTICE_TEXT)
        button.button(
            T.PRACTICE_OPEN[status],
            type='secondary' if status == 'done' else 'primary',
            width='stretch',
            on_click=_open,
            args=(PRACTICE.case,),
            key='v_practice',
        )


def practice_done() -> bool:
    h = next((h for h in DB.hands(USER['id']) if h['case_name'] == PRACTICE.case), None)
    return h is not None and h['status'] == 'done'


def list_page() -> None:
    signals()
    st.title(T.LIST_TITLE)
    mine = {h['case_name']: h for h in DB.hands(USER['id'])}
    practice_status = mine.get(PRACTICE.case, {}).get('status')
    locked = USER['role'] == 'expert' and practice_status != 'done'  # protocol: practice before the study hands
    practice_card(practice_status)
    for col, tier in zip(st.columns(3), ('P1', 'P2', 'other'), strict=True):
        status = [mine.get(r.case, {}).get('status') for r in ROWS if r.tier == tier]
        done = status.count('done')
        busy = sum(s in ('phase1', 'phase2') for s in status)
        with col:
            st.metric(T.TIER_NAMES[tier], T.TIER_DONE.format(done=done, total=len(status)))
            text = T.TIER_PROGRESS + (T.IN_PROGRESS.format(n=busy) if busy else '')
            st.progress(done / len(status) if status else 0.0, text=text)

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
    status = [mine.get(r.case, {}).get('status') for r in rows]
    table = pd.DataFrame(
        {
            T.COL_TIER: [T.TIER_NAMES[r.tier] for r in rows],
            T.COL_PATIENT: [r.patient for r in rows],
            T.COL_VISIT: [fmt_date(r.date) for r in rows],
            T.COL_SIDE: [T.SIDES[r.side] for r in rows],
            T.COL_STATUS: [T.STATUS[s] for s in status],
        }
    )
    styled = table.style.apply(lambda _: [STATUS_CSS.get(s, '') for s in status], subset=[T.COL_STATUS])
    if locked:
        st.info(T.PRACTICE_FIRST, icon=':material/lock:')
    else:
        st.caption(T.LIST_CLICK)
    st.dataframe(
        styled,
        hide_index=True,
        width='stretch',
        height=min(620, 38 + 35 * len(rows)),
        on_select='ignore' if locked else _open_selected,
        selection_mode='single-cell',
        key='v_table',
    )


# ------------------------------------------------------------------ one hand


def _back() -> None:
    st.query_params.clear()
    for k in ('v_opened', 'v_hid', 'v_joint', 'v_table', 'v_phase'):
        st.session_state.pop(k, None)


def _select(hid: int, joint: str, phase: int = 1) -> None:
    if st.session_state.get('v_joint') != joint:
        st.session_state['v_joint'] = joint
        DB.log(USER['id'], 'open_joint', hid, phase, joint, session=SID)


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
def _confirm(hid: int, row: web.HandRow, order: list[str]) -> None:
    st.write(T.CONFIRM_TEXT)
    yes, no = st.columns(2)
    if yes.button(T.CONFIRM_YES, type='primary', width='stretch'):
        mo = outputs(row)
        DB.submit_phase1(hid, order, {j: mo.snapshot(row.case, j) for j in order}, session=SID)
        st.rerun()
    if no.button(T.CONFIRM_NO, width='stretch'):
        st.rerun()


def phase1(hid: int, row: web.HandRow) -> None:
    hand = hand_of(row)
    order = [j for j in T.JOINT_NAMES if j in hand.joints]
    scores = DB.phase1(hid)
    joint = st.session_state.get('v_joint')
    if joint not in order:
        joint = next((j for j in order if not _answered(scores.get(j))), order[0])
        _select(hid, joint)

    signals(hid, 1, joint)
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

        with st.container(key='tour_hand'):
            hand_view('v_hand', grey(str(hand.hand_path)), boxes, joint, on_click=on_click, max_height=560)
            html(view.legend(T.LEGEND1))

    i = order.index(joint)
    with mid, st.container(key='tour_roi'):
        roi_view('v_roi', grey(str(hand.joints[joint].roi_path)), f'ROI {joint}', size=440)

    with right:
        st.markdown(f'#### {joint} · {T.JOINT_NAMES[joint]}')
        st.caption(T.JOINT_OF.format(i=i + 1, n=len(order)))

        ks, ku, kc = _keys(hid, joint)
        sc = scores.get(joint)
        if ks not in st.session_state:
            st.session_state[ks] = sc['score'] if sc else None
            st.session_state[ku] = bool(sc['ungradable']) if sc else False
            st.session_state[kc] = sc['confidence'] if sc else None
        with st.container(key='tour_score'):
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
                T.NEXT,
                icon=':material/arrow_forward:',
                type='primary',
                width='stretch',
                on_click=_select,
                args=(hid, nxt),
            )
            with st.expander(T.GRADES_TITLE):
                st.markdown(T.GRADES_TEXT)

    st.divider()
    n_done = sum(_answered(scores.get(j)) for j in order)
    with st.container(key='tour_submit'):
        st.progress(n_done / len(order), text=T.PROGRESS.format(n=n_done, total=len(order)))
        submit = st.button(
            T.SUBMIT, type='primary', icon=':material/lock:', disabled=n_done < len(order), help=T.SUBMIT_HELP
        )
    if submit:
        _confirm(hid, row, order)
    guide(hid, 1)


# ------------------------------------------------------------------ phase 2


def _keys2(hid: int, joint: str) -> tuple[str, str, str, str]:
    """Widget keys of the joint's decision, revised score, range judgement and CAM rating."""
    return tuple(f'v_{k}2_{hid}_{joint}' for k in ('d', 'r', 'k', 'm'))


def _save2(hid: int, joint: str) -> None:
    """Store the joint's phase-2 widgets. "Revise" without a score yet is kept on the page only."""
    kd, kr, kk, km = _keys2(hid, joint)
    decision = st.session_state.get(kd)
    if decision != 'revise':
        st.session_state[kr] = None
    revised = st.session_state.get(kr)
    stored = None if decision == 'revise' and revised is None else decision
    DB.set_phase2(hid, joint, stored, revised, st.session_state.get(kk), st.session_state.get(km), session=SID)


def _complete(r: dict) -> bool:
    return r['decision'] is not None and r['range_ok'] is not None and r['cam_rating'] is not None


def _blind_text(score: int | None) -> str:
    return T.NOT_GRADED if score is None else str(score)


def _range_text(lo: int, hi: int) -> str:
    return str(lo) if lo == hi else f'{lo}–{hi}'


def _save_note(hid: int) -> None:
    """Store the free note as soon as the field is left, not only at "Tandai selesai"."""
    DB.set_note(hid, st.session_state.get(f'v_note_{hid}'), session=SID)


@st.dialog(T.FINISH_TITLE)
def _confirm_finish(hid: int) -> None:
    st.write(T.FINISH_TEXT)
    yes, no = st.columns(2)
    if yes.button(T.FINISH_YES, type='primary', width='stretch'):
        note = (st.session_state.get(f'v_note_{hid}') or '').strip() or None
        DB.finish_hand(hid, note, session=SID)
        st.rerun()
    if no.button(T.CONFIRM_NO, width='stretch'):
        st.rerun()


def phase2(hid: int, row: web.HandRow) -> None:
    hand = hand_of(row)
    order = [j for j in T.JOINT_NAMES if j in hand.joints]
    reviews = DB.phase2(hid)
    todo = [j for j in order if reviews[j]['differs'] == 1 and not _complete(reviews[j])]
    joint = st.session_state.get('v_joint')
    if joint not in order:
        joint = todo[0] if todo else order[0]
        _select(hid, joint, 2)
    r = reviews[joint]

    signals(hid, 2, joint)
    st.markdown(f'**{T.PHASE2}** · {T.PHASE2_INTRO}')
    left, mid, right = st.columns([4, 4, 3], gap='medium')
    with left:
        boxes = []
        for j in order:
            rj, e = reviews[j], hand.joints[j]
            text = ('–' if rj['blind_score'] is None else str(rj['blind_score'])) + (' ≠' if rj['differs'] else '')
            if _complete(rj):
                text += ' ✓'
            x, y, w, h = e.bbox
            boxes.append({'joint': j, 'x': x, 'y': y, 'w': w, 'h': h, 'tone': rj['flag'], 'text': text})

        def on_click() -> None:
            picked = clicked_value('v_hand2')
            if picked:
                _select(hid, picked, 2)

        with st.container(key='tour_hand'):
            hand_view('v_hand2', grey(str(hand.hand_path)), boxes, joint, on_click=on_click, max_height=560)
            html(view.legend(T.LEGEND2, T.LEGEND2_MARKS))

    i = order.index(joint)
    with mid, st.container(key='tour_roi'):
        mo = outputs(row)
        cam = mo.cam[mo.index(row.case, joint)][mo.classes.index(r['model_grade'])]
        roi_view(
            'v_roi2',
            grey(str(hand.joints[joint].roi_path)),
            f'ROI {joint}',
            size=440,
            cam=cam,
            cam_label=T.CAM_LABEL.format(g=r['model_grade']),
        )
        html(
            view.prob_bars(
                r['model_probs'],
                r['range_lo'],
                r['range_hi'],
                r['model_grade'],
                r['blind_score'],
                r['flag'],
                T.PROBS,
                T.NO_GRADE4,
                T.NO_GRADE4_HELP,
                T.MARK_MODEL,
                T.MARK_YOU,
            )
        )

    with right:
        st.markdown(f'#### {joint} · {T.JOINT_NAMES[joint]}')
        st.caption(T.JOINT_OF.format(i=i + 1, n=len(order)))
        blind = r['blind_score']
        with st.container(key='tour_model'):
            html(
                view.score_cards(
                    '–' if blind is None else str(blind),
                    T.BLIND,
                    T.LOCKED if blind is not None else f'{T.NOT_GRADED} · {T.LOCKED}',
                    r['model_grade'],
                    T.MODEL_GRADE,
                    T.RANGE_OF.format(r=_range_text(r['range_lo'], r['range_hi'])),
                    r['flag'],
                    T.FLAG_BADGE[r['flag']],
                    bool(r['differs']),
                    T.DIFFERS,
                    T.SAME,
                )
            )

        req = T.REQUIRED if r['differs'] else T.OPTIONAL
        kd, kr, kk, km = _keys2(hid, joint)
        if kd not in st.session_state:
            st.session_state[kd] = 'revise' if r['decision'] == 'revise' else r['decision']
            st.session_state[kr] = r['revised_score']
            st.session_state[kk] = None if r['range_ok'] is None else bool(r['range_ok'])
            st.session_state[km] = r['cam_rating']
        with st.container(key='tour_review'):
            keep = T.KEEP.format(s=_blind_text(r['blind_score']))
            st.segmented_control(
                T.DECISION.format(r=req),
                ['keep', 'revise'],
                format_func=lambda v: keep if v == 'keep' else T.REVISE,
                key=kd,
                on_change=_save2,
                args=(hid, joint),
            )
            if st.session_state.get(kd) == 'revise':
                st.segmented_control(
                    T.REVISED,
                    [g for g in SCORE_OPTIONS if g != r['blind_score']],
                    key=kr,
                    on_change=_save2,
                    args=(hid, joint),
                )
            st.segmented_control(
                T.RANGE_OK.format(r=req),
                [True, False],
                format_func=T.YES_NO.get,
                key=kk,
                on_change=_save2,
                args=(hid, joint),
            )
            st.segmented_control(
                T.CAM_RATING.format(r=req), [1, 2, 3, 4, 5], key=km, on_change=_save2, args=(hid, joint)
            )
            st.caption(T.CAM_SCALE)
        prev_col, next_col = st.columns(2)
        prev_col.button(
            T.PREV,
            icon=':material/arrow_back:',
            width='stretch',
            disabled=i == 0,
            on_click=_select,
            args=(hid, order[max(i - 1, 0)], 2),
        )
        later = order[i + 1 :] + order[:i]
        nxt = next((j for j in later if j in todo), order[(i + 1) % len(order)])
        next_col.button(
            T.NEXT,
            icon=':material/arrow_forward:',
            type='primary',
            width='stretch',
            on_click=_select,
            args=(hid, nxt, 2),
        )

    st.divider()
    n_diff = sum(reviews[j]['differs'] == 1 for j in order)
    n_ok = n_diff - len(todo)
    with st.container(key='tour_submit'):
        st.progress(n_ok / n_diff if n_diff else 1.0, text=T.PROGRESS2.format(n=n_ok, total=n_diff))
        kn = f'v_note_{hid}'
        if kn not in st.session_state:  # after a lost connection or a reload, the stored note comes back
            st.session_state[kn] = DB.hand(hid)['note'] or ''
        st.text_area(T.NOTE, key=kn, height=80, on_change=_save_note, args=(hid,))
        finish = st.button(
            T.FINISH, type='primary', icon=':material/task_alt:', disabled=bool(todo), help=T.FINISH_HELP
        )
    if finish:
        _confirm_finish(hid)
    guide(hid, 2)


def summary(hid: int, row: web.HandRow) -> None:
    signals()
    st.success(T.DONE, icon=':material/task_alt:')
    reviews = DB.phase2(hid)
    order = [j for j in T.JOINT_NAMES if j in reviews]
    rows = [reviews[j] for j in order]
    st.dataframe(
        pd.DataFrame(
            {
                T.COL_JOINT: [f'{j} · {T.JOINT_NAMES[j]}' for j in order],
                T.COL_BLIND: [_blind_text(r['blind_score']) for r in rows],
                T.COL_MODEL: [r['model_grade'] for r in rows],
                T.COL_RANGE: [_range_text(r['range_lo'], r['range_hi']) for r in rows],
                T.COL_DECISION: [T.DECISION_NAMES[r['decision']] for r in rows],
                T.COL_FINAL: [
                    _blind_text(r['revised_score'] if r['decision'] == 'revise' else r['blind_score']) for r in rows
                ],
            }
        ),
        hide_index=True,
        width='stretch',
    )
    note = DB.hand(hid)['note']
    if note:
        st.caption(f'{T.NOTE}: {note}')


def hand_page(row: web.HandRow) -> None:
    back, guide_col = st.columns([5, 1])
    back.button(T.BACK, icon=':material/arrow_back:', on_click=_back)
    if st.session_state.get('v_opened') != row.case:
        ctx = web.context_id(DB, DOC, MO)
        hid = DB.start_hand(USER['id'], row.case, row.patient, row.visit, row.side, row.tier, ctx, session=SID)
        st.session_state.update(v_opened=row.case, v_hid=hid)
        st.session_state.pop('v_joint', None)
    hid = st.session_state['v_hid']
    h = DB.hand(hid)
    phase = {'phase1': 1, 'phase2': 2}.get(h['status'])
    if phase:
        with guide_col:
            st.button(
                T.GUIDE,
                icon=':material/help:',
                help=T.GUIDE_HELP,
                on_click=replay_guide,
                args=(phase,),
                key='v_guide_btn',
                width='stretch',
            )
    if row.tier == 'practice':
        st.markdown(f'### {T.PRACTICE_TITLE}')
    else:
        st.markdown(f'### {T.HAND_TITLE.format(p=row.patient)} · {T.TIER_NAMES[row.tier]}')
    if h['status'] == 'phase1':
        phase1(hid, row)
    elif h['status'] == 'phase2':
        if st.session_state.get('v_phase') != 2:  # just submitted, or reopened in phase 2: start on a to-do joint
            st.session_state.pop('v_joint', None)
        phase2(hid, row)
    else:
        summary(hid, row)
    st.session_state['v_phase'] = {'phase1': 1, 'phase2': 2}.get(h['status'])


# ------------------------------------------------------------------ page

if S.dev_user:
    st.caption(T.DEV_USER_NOTE.format(u=S.dev_user))
elif USER['role'] == 'superadmin':
    st.caption(T.ADMIN_NOTE)
elif DEMO:
    st.caption(T.DEMO_NOTE)
case = st.query_params.get('hand')
if case in BY_CASE and (case == PRACTICE.case or USER['role'] != 'expert' or practice_done()):
    hand_page(BY_CASE[case])
else:
    list_page()
st.divider()
st.caption(
    'Citra: RAM-H1200 v1 (CC BY-NC-SA 4.0), hanya untuk riset non-komersial. '
    '[Sumber dataset](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1).'
)
