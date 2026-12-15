"""Prediction for one whole hand: upload a radiograph, or pick an example, and see every joint's grade and the hand
score.

The page starts with the upload area and, from the selected run's ``predictions.csv``, the ten test hands it graded
best (twenty), to pick instead of uploading. The image is matched to a dataset hand pixel for pixel (there is no joint
detector), its annotated joint boxes are cut from it and graded by the selected model, and the result is drawn by
``components/predict_view.js``. The upload is kept in memory only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import text_id as TI
import text_pred as T
from components import png_data_url, predict_view
from sim.official import load_calibration
from sim.predict import (
    UPLOAD_TYPES,
    HandPrediction,
    RankedHand,
    best_hands,
    build_index,
    decode_upload,
    find_hand,
    predict_hand,
    present_splits,
    rank_key,
    ranked,
)
from ui import fmt_date, model, recipe, runs, settings, split_index

SPLITS = ('train', 'val', 'test')
# SvdH grade -> (box colour, text colour on it): green, yellow-green, yellow, yellow-orange, orange, red with rising
# erosion (grade 4 does not occur in the dataset, so orange is not used by the model's classes)
GRADE_COLORS = {
    0: ('#40c057', '#0b2e13'),
    1: ('#94d82d', '#1b2e05'),
    2: ('#fcc419', '#2b2100'),
    3: ('#ffa31a', '#2b1a00'),
    4: ('#fd7e14', '#2b1300'),
    5: ('#e03131', '#ffffff'),
}


@st.cache_resource(show_spinner=False)
def hand_index(be_root: str, joints: tuple[str, ...]):
    return build_index({s: split_index(be_root, s, joints) for s in present_splits(Path(be_root), SPLITS)})


def _predict(img, ref, run, seed: int) -> HandPrediction:
    rec = recipe(str(run.weights_run))
    return predict_hand(
        img,
        ref,
        S.joints,
        model(str(run.weights_run), seed, len(S.classes)),
        rec.input_size,
        rec.resize_mode,
        rec.resize_impl,
        rec.in_channels,
        rec.normalize,
        calibration(str(run.path), seed, S.classes),
        S.classes,
    )


@st.cache_data(show_spinner=False, max_entries=16)
def examples(run_name: str, seed: int, n: int = 20, pool: int = 30) -> list[RankedHand]:
    """The ``n`` best of the ``pool`` best hands of the run's ``predictions.csv``, ranked again by the page's own CPU
    prediction, so that an example shows what its caption says (a joint whose top two grades are almost tied can flip
    between the GPU logits of the run and the CPU)."""
    run = by_name[run_name]
    path = run.path / f's{seed}' / 'predictions.csv'
    if not path.is_file():
        return []
    index = hand_index(str(S.be_root), S.joints)
    out = []
    for h in best_hands(path, pool):
        ref = index.hands.get(h.case)
        img = None if ref is None else decode_upload(ref.hand.hand_path.read_bytes())
        if img is not None:
            out.append(ranked(_predict(img, ref, run, seed)))
    return sorted(out, key=rank_key)[:n]


@st.cache_data(show_spinner=False, max_entries=64)
def thumbnail(path: str, width: int = 150, height: int = 240):
    """The radiograph scaled into a fixed black box, so that every example has the same shape."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape[:2]
    f = min(width / w, height / h)
    small = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    box = np.zeros((height, width), np.uint8)
    y, x = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    box[y : y + small.shape[0], x : x + small.shape[1]] = small
    return box


@st.cache_resource(show_spinner=False, max_entries=8)
def calibration(run_path: str, seed: int, classes: tuple[int, ...]):
    return load_calibration(Path(run_path), seed, list(classes))


def choose(label: str, options: list, key: str, default=None):
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]
    return st.sidebar.selectbox(label, options, key=key)


def view_data(p: HandPrediction, result_id: str) -> dict:
    return {
        'id': result_id,
        'classes': list(p.classes),
        'colors': {str(g): list(GRADE_COLORS[g]) for g in p.classes},
        'total': p.total,
        'text': T.VIEW,
        'joints': [
            {
                'joint': j.joint,
                'x': j.x,
                'y': j.y,
                'w': j.w,
                'h': j.h,
                'grade': j.grade,
                'lo': j.lo,
                'hi': j.hi,
                'probs': j.probs,
                'conf': j.confidence,
                'label': j.label,
                'roiFull': png_data_url(j.roi),
            }
            for j in p.joints
        ],
    }


S = settings()
with_weights = [r for r in runs(str(S.runs_root)) if r.has_weights]
if not with_weights:
    st.error(T.NO_RUNS)
    st.stop()
if not (S.be_root / 'test' / '_annotation_be_scores.json').is_file():
    st.error(T.NO_DATA)
    st.stop()

by_name = {r.name: r for r in with_weights}
run = by_name[choose(TI.SB_MODEL, list(by_name), 'pred_run', default=S.default_run)]
seed = choose(TI.SB_SEED, list(run.seeds), 'pred_seed', default=42)

st.title(T.TITLE)


def _uploaded() -> None:
    st.session_state.pop('pred_pick', None)  # an upload replaces a picked example


def _pick(case: str) -> None:
    st.session_state['pred_pick'] = case
    st.session_state['pred_nonce'] = st.session_state.get('pred_nonce', 0) + 1  # clears the uploader


up = st.file_uploader(
    T.UPLOAD,
    type=list(UPLOAD_TYPES),
    help=T.UPLOAD_HELP,
    key=f'pred_upload_{st.session_state.get("pred_nonce", 0)}',
    label_visibility='collapsed',
    on_change=_uploaded,
)
index = hand_index(str(S.be_root), S.joints)
pick = st.session_state.get('pred_pick')
if up is not None:
    name, data = up.name, up.getvalue()
elif pick in index.hands:
    name, data = f'{pick}.bmp', index.hands[pick].hand.hand_path.read_bytes()
else:
    name = data = None

with st.spinner(T.PREPARING):
    best = examples(run.name, seed)
if best:
    with st.expander(T.EXAMPLES, expanded=data is None, icon=':material/star:'):
        per_row = 10
        for start in range(0, len(best), per_row):
            chunk = list(enumerate(best[start : start + per_row], start=start + 1))
            for col, (rank, ex) in zip(st.columns(per_row), chunk, strict=False):
                ref = index.hands.get(ex.case)
                if ref is None:
                    continue
                with col:
                    st.image(thumbnail(str(ref.hand.hand_path)), width='stretch')
                    st.button(
                        f'#{rank}',
                        key=f'pred_ex_{ex.case}',
                        help=ex.case,
                        on_click=_pick,
                        args=(ex.case,),
                        type='primary' if up is None and pick == ex.case else 'secondary',
                        width='stretch',
                    )
                    st.caption(
                        T.EXAMPLE_CAPTION.format(
                            patient=ref.patient.split('_')[-1],
                            side=T.SIDES.get(ref.hand.side, '?'),
                            exact=ex.exact,
                            n=ex.joints,
                            total=ex.pred_total,
                        )
                    )

if data is None:
    st.session_state.pop('pred_result', None)
    st.stop()

key = (hashlib.sha256(data).hexdigest(), run.name, seed)
cached = st.session_state.get('pred_result')
if cached is None or cached[0] != key:
    with st.spinner(T.WORKING):
        img = decode_upload(data)
        if img is None:
            st.error(T.ERR_DECODE)
            st.stop()
        ref = find_hand(img, index, name)
        if ref is None:
            st.error(T.ERR_NOT_FOUND)
            st.stop()
        pred = _predict(img, ref, run, seed)
    st.session_state['pred_result'] = (key, img, pred)
_, img, pred = st.session_state['pred_result']

if not pred.joints:
    st.error(T.ERR_NO_JOINTS)
    st.stop()

ref = pred.ref
st.caption(
    T.FOUND.format(
        case=ref.hand.case, patient=ref.patient, date=fmt_date(ref.visit_date), side=T.SIDES.get(ref.hand.side, '?')
    )
)
predict_view('pred_view', img, view_data(pred, f'{key[0][:16]}-{run.name}-{seed}'))
off = [j.joint for j in pred.joints if not j.exact]
if off:
    st.warning(T.NOT_EXACT.format(n=len(off), joints=', '.join(off)))
st.divider()
st.caption(TI.ATTRIBUTION)
