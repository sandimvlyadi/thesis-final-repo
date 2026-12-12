"""One joint through the final model, step by step, on one scrolling page."""

from __future__ import annotations

import streamlit as st

import text_id as T
import text_val as T_VAL
from steps import (
    Ctx,
    s01_image,
    s02_resize,
    s03_tensor,
    s04_conv1,
    s05_bn_relu,
    s06_maxpool,
    s07_residual,
    s08_gap,
    s09_linear,
    s10_temperature,
    s11_conformal,
    s12_result,
)
from ui import POS_KEY, fmt_date, grey, model_input_image, recipe, runs, settings, split_index
from validation import practice, web

STEPS = [
    s01_image,
    s02_resize,
    s03_tensor,
    s04_conv1,
    s05_bn_relu,
    s06_maxpool,
    s07_residual,
    s08_gap,
    s09_linear,
    s10_temperature,
    s11_conformal,
    s12_result,
]
DONE = {f'langkah-{i + 1}' for i in range(len(STEPS))}


def choose(label: str, options: list, key: str, fmt=str, default=None):
    """Selectbox whose stored value falls back to ``default`` (or the first option) when it is no longer offered."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]
    return st.sidebar.selectbox(label, options, key=key, format_func=fmt)


S = settings()
all_runs = runs(str(S.runs_root))
if not all_runs:
    st.error(T.NO_RUNS)
    st.stop()
if not (S.be_root / 'test' / '_annotation_be_scores.json').is_file():
    st.error(T.NO_DATA)
    st.stop()

# ------------------------------------------------------------------ who may see what (protocol: "Akses per peran")

# Experts see only the locked model and only hands they have finished (the practice hand included), without dataset
# labels: a hand still to score must not be seen with the model's outputs first.
ALLOWED: dict[str, set[str]] | None = None  # split -> cases; None = everything
if not S.dev_user:
    _f = web.files(S)
    _user = web.current_user(S, web.store(str(_f.db))) if _f.ready else None
    if _user is not None and _user['role'] == 'expert':
        ALLOWED = {}
        practice_case = web.practice_doc(str(_f.practice))['case']
        for h in web.store(str(_f.db)).hands(_user['id']):
            if h['status'] == 'done':
                split_of = practice.SPLIT if h['case_name'] == practice_case else web.SPLIT
                ALLOWED.setdefault(split_of, set()).add(h['case_name'])
        if not ALLOWED:
            st.title(T.APP_TITLE)
            st.info(T_VAL.SIM_EXPERT_EMPTY)
            st.stop()

# ------------------------------------------------------------------ selection (sidebar)

by_name = {r.name: r for r in all_runs}
if ALLOWED is not None and web.MODEL_RUN in by_name:
    by_name = {web.MODEL_RUN: by_name[web.MODEL_RUN]}
default_run = S.default_run if S.default_run in by_name else next((r.name for r in all_runs if r.has_weights), None)
run = by_name[choose(T.SB_MODEL, list(by_name), 'sel_run', default=default_run)]
seed = choose(T.SB_SEED, [web.MODEL_SEED] if ALLOWED is not None else list(run.seeds), 'sel_seed', default=42)
split = choose(T.SB_SPLIT, [s for s in T.SPLITS if ALLOWED is None or s in ALLOWED], 'sel_split', fmt=T.SPLITS.get)

patients = split_index(str(S.be_root), split, S.joints)
if ALLOWED is not None:
    patients = {
        p: e
        for p, e in patients.items()
        if any(h.case in ALLOWED[split] for v in e.visits.values() for h in v.hands.values())
    }
pid = choose(
    T.SB_PATIENT,
    list(patients),
    'sel_patient',
    fmt=lambda p: f'{p} · {sum(len(v.hands) for v in patients[p].visits.values())} tangan',
)
visits = patients[pid].visits
if ALLOWED is not None:
    visits = {k: v for k, v in visits.items() if any(h.case in ALLOWED[split] for h in v.hands.values())}
vid = choose(T.SB_VISIT, list(visits), 'sel_visit', fmt=lambda v: fmt_date(visits[v].date))
hands = visits[vid].hands
if ALLOWED is not None:
    hands = {s: h for s, h in hands.items() if h.case in ALLOWED[split]}
side = choose(T.SB_SIDE, list(hands), 'sel_side', fmt=T.SIDES.get)
hand = hands[side]
joint = choose(T.SB_JOINT, [j for j in S.joints if j in hand.joints], 'sel_joint')
entry = hand.joints[joint]

rec = recipe(str(run.path))
if st.sidebar.button(T.POS_RESET, icon=':material/center_focus_strong:'):
    st.session_state.pop(POS_KEY, None)
    st.rerun()

st.sidebar.divider()
st.sidebar.markdown(f'**{T.SB_TOC}**')
st.sidebar.markdown(
    '\n'.join(
        f'- [{title}](#{anchor})' if anchor in DONE else f'- {title} · _{T.STEP_PENDING}_' for anchor, title in T.STEPS
    )
)
if run.reuses_weights:
    st.sidebar.caption(T.REUSES_WEIGHTS.format(src=run.weights_run.name))

# ------------------------------------------------------------------ page

st.title(T.APP_TITLE)

ctx = Ctx(
    s=S,
    run=run,
    seed=seed,
    split=split,
    patient=patients[pid],
    visit=visits[vid],
    hand=hand,
    joint=joint,
    entry=entry,
    hand_img=grey(str(hand.hand_path)),
    roi=grey(str(entry.roi_path)),
    recipe=rec,
    roi_in=model_input_image(str(entry.roi_path), rec.input_size, rec.resize_mode, rec.resize_impl),
    show_labels=ALLOWED is None,
)
for step in STEPS:
    step.render(ctx)

st.divider()
st.caption(T.ATTRIBUTION)
