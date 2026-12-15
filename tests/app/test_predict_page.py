"""The prediction page: decoding an upload, finding its dataset hand, cutting the joints and grading them.

Synthetic data throughout (the dataset of ``test_catalog``) and a stand-in model; the real dataset and checkpoint are
covered at the end (skipped when absent).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sim.catalog import load_split
from sim.official import Calibration
from sim.predict import (
    build_index,
    crop_joints,
    decode_upload,
    find_hand,
    image_size,
    predict_hand,
    present_splits,
)
from thesis_final.data.transforms import read_roi, resize_roi

from test_catalog import BOXES, CASES, make_dataset

JOINTS = ('R', 'MCP-I')
CLASSES = (0, 1, 2, 3, 5)


def _index(tmp_path: Path):
    be = make_dataset(tmp_path)
    return build_index({'test': load_split(be, 'test', list(JOINTS))})


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode('.png', img)
    assert ok
    return buf.tobytes()


# ------------------------------------------------------------------ decoding


def test_decode_keeps_grey_values_of_grey_and_equal_channel_files():
    img = np.random.default_rng(0).integers(0, 256, (30, 20), dtype=np.uint8)
    assert np.array_equal(decode_upload(_png(img)), img)
    assert np.array_equal(decode_upload(_png(np.dstack([img, img, img]))), img)
    assert np.array_equal(decode_upload(_png(np.dstack([img, img, img, np.full_like(img, 255)]))), img)


def test_decode_rejects_what_is_not_an_8_bit_image():
    assert decode_upload(b'not an image') is None
    assert decode_upload(_png(np.zeros((8, 8), np.uint16))) is None


def test_image_size_from_the_bmp_header(tmp_path):
    p = tmp_path / 'a.bmp'
    cv2.imwrite(str(p), np.zeros((37, 21), np.uint8))
    assert image_size(p) == (37, 21)
    q = tmp_path / 'a.png'
    cv2.imwrite(str(q), np.zeros((5, 9), np.uint8))
    assert image_size(q) == (5, 9)
    assert image_size(tmp_path / 'missing.bmp') is None


# ------------------------------------------------------------------ finding the hand


def test_find_hand_by_pixels_whatever_the_file_name(tmp_path):
    index = _index(tmp_path)
    assert set(index.hands) == set(CASES)
    for case in CASES:
        img = cv2.imread(str(index.hands[case].hand.hand_path), cv2.IMREAD_GRAYSCALE)
        assert find_hand(img, index, 'renamed.png').hand.case == case
        assert find_hand(img, index, None).hand.case == case
        other = next(c for c in CASES if c != case)
        assert find_hand(img, index, f'{other}.bmp').hand.case == case  # a misleading name does not win


def test_present_splits_skips_a_split_that_is_not_on_disk(tmp_path):
    be = make_dataset(tmp_path)  # test split only, as on the server without train
    assert present_splits(be, ('train', 'val', 'test')) == ['test']


def test_find_hand_rejects_an_edited_image(tmp_path):
    index = _index(tmp_path)
    img = cv2.imread(str(index.hands[CASES[0]].hand.hand_path), cv2.IMREAD_GRAYSCALE)
    edited = img.copy()
    edited[0, 0] ^= 1
    assert find_hand(edited, index, f'{CASES[0]}.bmp') is None
    assert find_hand(img[:-1], index, f'{CASES[0]}.bmp') is None


# ------------------------------------------------------------------ cutting and grading


def test_crops_equal_the_dataset_rois(tmp_path):
    index = _index(tmp_path)
    hand = index.hands[CASES[1]].hand
    img = cv2.imread(str(hand.hand_path), cv2.IMREAD_GRAYSCALE)
    crops = crop_joints(img, hand, ('MCP-I', 'R', 'PIP-I'))  # PIP-I is not annotated: skipped
    assert [c.joint for c in crops] == ['MCP-I', 'R']
    for c in crops:
        roi = cv2.imread(str(hand.joints[c.joint].roi_path), cv2.IMREAD_GRAYSCALE)
        assert c.exact and np.array_equal(c.roi, roi)
        assert (c.x, c.y) == BOXES[c.joint][1]


def test_resize_roi_equals_read_roi(tmp_path):
    img = np.random.default_rng(3).integers(0, 256, (41, 57), dtype=np.uint8)
    p = tmp_path / 'roi.bmp'
    cv2.imwrite(str(p), img)
    for mode in ('stretch', 'pad_square'):
        for impl in ('x86', 'opencv'):
            assert np.array_equal(resize_roi(img, 32, mode, impl), read_roi(str(p), 32, mode, impl))


class _FixedModel:
    """Stand-in for the network: the same logits for every image of the batch."""

    def __init__(self, z):
        import torch

        self.z = torch.tensor(z, dtype=torch.float32)

    def __call__(self, x):
        return self.z.repeat(x.shape[0], 1)


def _cal() -> Calibration:
    return Calibration(
        T=2.0,
        alpha=0.1,
        grouping='class',
        groups=[],
        q=[0.8, 0.8, 0.8, 0.8, 0.8],
        q_source=['class'] * 5,
        n_cal=[10] * 5,
        tol=1e-9,
        t_grid=[],
        n_tune=0,
        min_class_n=0,
    )


def test_predict_hand_grades_every_annotated_joint(tmp_path):
    pytest.importorskip('torch')
    index = _index(tmp_path)
    ref = index.hands[CASES[0]]
    img = cv2.imread(str(ref.hand.hand_path), cv2.IMREAD_GRAYSCALE)
    z = [0.0, 0.5, 3.0, 2.5, -1.0]  # top-1 is class 2 (grade 2); class 3 is close behind
    pred = predict_hand(img, ref, JOINTS, _FixedModel(z), 16, 'stretch', 'x86', 1, 'none', _cal(), CLASSES)
    assert [j.joint for j in pred.joints] == list(JOINTS)
    p = np.exp(np.asarray(z) / 2.0)
    p /= p.sum()
    for j in pred.joints:
        assert j.model_input.shape == (16, 16)
        np.testing.assert_allclose(j.probs, p, atol=1e-6)
        assert j.grade == 2 and (j.lo, j.hi) == (2, 3)
        assert j.in_set == [False, False, True, True, False]
        assert j.confidence == pytest.approx(p.max())
    assert (pred.total, pred.total_lo, pred.total_hi) == (4, 4, 6)
    assert pred.total_label == sum(ref.hand.joints[j].label for j in JOINTS)
    assert (pred.T, pred.alpha, pred.classes) == (2.0, 0.1, CLASSES)


# ------------------------------------------------------------------ real dataset and checkpoint


def test_a_real_hand_through_the_real_model():
    pytest.importorskip('torch')
    from settings import load_settings
    from sim.catalog import discover_runs
    from sim.forward import checkpoint_path, load_model
    from sim.official import find, load_calibration, load_logits
    from sim.recipe import load_recipe

    s = load_settings()
    runs = [r for r in discover_runs(s.runs_root) if r.has_weights] if s.runs_root.is_dir() else []
    if not runs or not (s.be_root / 'test' / '_annotation_be_scores.json').is_file():
        pytest.skip('needs the RAM-H1200 dataset and run folders')
    run = runs[0]
    seed = run.seeds[0]
    index = build_index({'test': load_split(s.be_root, 'test', list(s.joints))})
    stored = load_logits(run.weights_run, seed, 'test')
    case = str(stored['case'][0])
    img = decode_upload(index.hands[case].hand.hand_path.read_bytes())
    ref = find_hand(img, index, 'upload.bmp')
    assert ref.hand.case == case
    rec = load_recipe(run.weights_run)
    model = load_model(checkpoint_path(run.weights_run, seed), rec.cfg.backbone, len(s.classes))
    cal = load_calibration(run.path, seed, list(s.classes))
    pred = predict_hand(
        img, ref, s.joints, model, rec.input_size, rec.resize_mode, rec.resize_impl, rec.in_channels,
        rec.normalize, cal, s.classes,
    )  # fmt: skip
    assert pred.joints and all(j.exact for j in pred.joints)
    for j in pred.joints:
        i = find(stored, case, j.joint)
        assert np.abs(stored['logits'][i] - j.logits).max() < 0.1  # CPU fp32 vs the training GPU


# ------------------------------------------------------------------ examples to pick


def test_best_hands_order_and_filter(tmp_path):
    from sim.predict import best_hands

    rows = ['case,patient,joint,pred_grade,p_0,p_1,set_lo,set_hi,set_size,true_grade']

    def hand(case, pairs, conf=0.8):
        for i, (pred, true) in enumerate(pairs):
            rows.append(f'{case},P,J{i},{pred},{conf},{1 - conf},0,1,2,{true}')

    hand('all_zero', [(0, 0)] * 4)  # no erosion: left out
    hand('short', [(1, 1)] * 3)  # fewer joints than asked: left out
    hand('perfect_low', [(1, 1)] + [(0, 0)] * 3, conf=0.7)
    hand('perfect_high', [(1, 1)] + [(0, 0)] * 3, conf=0.9)  # same as above, more confident
    hand('perfect_more_eroded', [(1, 1), (2, 2)] + [(0, 0)] * 2, conf=0.6)
    hand('two_off_same_total', [(1, 2), (2, 1)] + [(0, 0)] * 2)
    hand('one_off_total_off', [(1, 2)] + [(0, 0)] * 3)
    csv = tmp_path / 'predictions.csv'
    csv.write_text('\n'.join(rows) + '\n')

    got = best_hands(csv, n=10, min_joints=4)
    assert [h.case for h in got] == [
        'perfect_more_eroded',
        'perfect_high',
        'perfect_low',
        'one_off_total_off',  # one joint wrong beats two, even with a hand score that is off
        'two_off_same_total',
    ]
    first = got[0]
    assert (first.joints, first.exact, first.pred_total, first.true_total, first.eroded) == (4, 4, 3, 3, 2)
    assert (got[3].total_error, got[4].total_error) == (1, 0)
    assert [h.case for h in best_hands(csv, n=2, min_joints=4)] == ['perfect_more_eroded', 'perfect_high']


def test_ranked_from_a_page_prediction(tmp_path):
    pytest.importorskip('torch')
    from sim.predict import ranked

    index = _index(tmp_path)
    ref = index.hands[CASES[0]]
    img = cv2.imread(str(ref.hand.hand_path), cv2.IMREAD_GRAYSCALE)
    z = [0.0, 0.5, 3.0, 2.5, -1.0]  # grade 2 for every joint
    pred = predict_hand(img, ref, JOINTS, _FixedModel(z), 16, 'stretch', 'x86', 1, 'none', _cal(), CLASSES)
    r = ranked(pred)
    labels = [ref.hand.joints[j].label for j in JOINTS]
    assert (r.case, r.joints, r.pred_total, r.true_total) == (CASES[0], 2, 4, sum(labels))
    assert r.exact == sum(g == 2 for g in labels) and r.eroded == sum(g > 0 for g in labels)
    assert r.confidence == pytest.approx(pred.joints[0].confidence)
