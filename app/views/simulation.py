"""One joint through the final model, step by step, on one scrolling page."""

from __future__ import annotations

import streamlit as st

import text_id as T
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

# ------------------------------------------------------------------ selection (sidebar)

by_name = {r.name: r for r in all_runs}
default_run = S.default_run if S.default_run in by_name else next((r.name for r in all_runs if r.has_weights), None)
run = by_name[choose(T.SB_MODEL, list(by_name), 'sel_run', default=default_run)]
seed = choose(T.SB_SEED, list(run.seeds), 'sel_seed', default=42)
split = choose(T.SB_SPLIT, list(T.SPLITS), 'sel_split', fmt=T.SPLITS.get)

patients = split_index(str(S.be_root), split, S.joints)
pid = choose(
    T.SB_PATIENT,
    list(patients),
    'sel_patient',
    fmt=lambda p: f'{p} · {sum(len(v.hands) for v in patients[p].visits.values())} tangan',
)
visits = patients[pid].visits
vid = choose(T.SB_VISIT, list(visits), 'sel_visit', fmt=lambda v: fmt_date(visits[v].date))
hands = visits[vid].hands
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
)
for step in STEPS:
    step.render(ctx)

st.divider()
st.caption(T.ATTRIBUTION)
