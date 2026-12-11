"""Run discovery, the dataset index and ROI provenance, on a tiny synthetic dataset and fake run folders."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from sim.catalog import discover_runs, load_split, locate_roi, read_metadata, visit_of

CASES = ['JP_SYN_P0001_20200101_11_L', 'JP_SYN_P0001_20200101_11_R', 'JP_SYN_P0001_20210505_12_L']
# joint -> (bbox, crop origin as the dataset would have cut it)
BOXES = {
    'MCP-I': ((40.0, 30.0, 20.0, 20.0), (40, 30)),  # integer box
    'R': ((70.6, 80.4, 24.0, 24.0), (71, 80)),  # fractional box: rounded origin
}


def make_dataset(tmp: Path) -> Path:
    """``<tmp>/ds`` in the RAM-H1200 layout; returns the BE root."""
    rng = np.random.default_rng(0)
    be = tmp / 'ds' / 'SvdH_Scoring' / 'SvdH_BE_Scoring'
    seg = tmp / 'ds' / 'Segmentation' / 'test'
    (be / 'test').mkdir(parents=True)
    seg.mkdir(parents=True)
    scores, images, anns = {}, [], []
    cats = [{'id': i, 'name': j} for i, j in enumerate(BOXES)]
    for img_id, case in enumerate(CASES):
        hand = rng.integers(0, 256, (160, 120), dtype=np.uint8)
        cv2.imwrite(str(seg / f'{case}.bmp'), hand)
        (be / 'test' / case).mkdir()
        scores[f'{case}.bmp'] = {}
        images.append({'id': img_id, 'file_name': f'{case}.bmp'})
        for cat_id, (joint, (bbox, (x0, y0))) in enumerate(BOXES.items()):
            w, h = int(bbox[2]), int(bbox[3])
            cv2.imwrite(str(be / 'test' / case / f'{joint}.bmp'), hand[y0 : y0 + h, x0 : x0 + w])
            scores[f'{case}.bmp'][f'BE_{joint}'] = cat_id
            anns.append({'image_id': img_id, 'category_id': cat_id, 'bbox': list(bbox), 'angle': 12.5})
    (be / 'test' / '_annotation_be_scores.json').write_text(json.dumps(scores))
    coco = {'images': images, 'annotations': anns, 'categories': cats}
    (be / 'test' / '_annotations_be_joint_detection.coco.json').write_text(json.dumps(coco))
    return be


def test_load_split_groups_patients_visits_hands(tmp_path):
    be = make_dataset(tmp_path)
    patients = load_split(be, 'test', ['R', 'MCP-I'])
    assert list(patients) == ['SYN_P0001']
    visits = patients['SYN_P0001'].visits
    assert list(visits) == ['JP_SYN_P0001_20200101_11', 'JP_SYN_P0001_20210505_12']  # sorted by date
    assert list(visits['JP_SYN_P0001_20200101_11'].hands) == ['L', 'R']
    hand = visits['JP_SYN_P0001_20200101_11'].hands['L']
    assert set(hand.joints) == {'R', 'MCP-I'}
    assert hand.joints['R'].bbox == BOXES['R'][0]
    assert hand.joints['MCP-I'].label == 0
    assert hand.hand_path.name == 'JP_SYN_P0001_20200101_11_L.bmp'
    assert visit_of(hand.case) == 'JP_SYN_P0001_20200101_11'


def test_locate_roi_finds_the_exact_crop(tmp_path):
    be = make_dataset(tmp_path)
    hand_entry = load_split(be, 'test', ['R', 'MCP-I'])['SYN_P0001'].visits['JP_SYN_P0001_20200101_11'].hands['R']
    img = cv2.imread(str(hand_entry.hand_path), cv2.IMREAD_GRAYSCALE)
    for joint, (bbox, (x0, y0)) in BOXES.items():
        roi = cv2.imread(str(hand_entry.joints[joint].roi_path), cv2.IMREAD_GRAYSCALE)
        loc = locate_roi(img, roi, bbox)
        assert loc.exact and (loc.x, loc.y) == (x0, y0)


def test_locate_roi_falls_back_to_floor_and_search():
    rng = np.random.default_rng(1)
    hand = rng.integers(0, 256, (100, 100), dtype=np.uint8)
    roi = hand[20:40, 30:50]
    assert locate_roi(hand, roi, (30.7, 20.6, 20, 20)).rule == 'floor'  # rounding would give (31, 21)
    loc = locate_roi(hand, roi, (32.0, 21.0, 20, 20))  # off by (2, 1): found by the neighbourhood search
    assert (loc.exact, loc.rule, loc.x, loc.y) == (True, 'search', 30, 20)
    assert not locate_roi(hand, np.zeros((20, 20), np.uint8), (30, 20, 20, 20)).exact


def _fake_run(root: Path, name: str, seeds=(42, 1337), weights=True, grouping='dgcp', source: str | None = None):
    run = root / name
    run.mkdir(parents=True)
    (run / 'config.yaml').write_text('run: {}\n')
    for s in seeds:
        d = run / f's{s}'
        d.mkdir()
        (d / 'calibration.json').write_text(json.dumps({'grouping': grouping, 'alpha': 0.1}))
        if weights:
            (d / 'model_best.pt').write_bytes(b'0')
    if source:
        (run / 'results.json').write_text(json.dumps({'source_logits': {'dir': source}}))
    return run


def test_discover_runs_resolves_reused_weights_by_folder_name(tmp_path):
    runs = tmp_path / 'runs'
    base = _fake_run(runs, 'a_final')
    _fake_run(runs, 'b_conf_marginal', weights=False, grouping='marginal', source='/other/machine/runs/a_final')
    _fake_run(runs, 'c_orphan', weights=False, source='/elsewhere/missing_run')
    (runs / 'd_not_a_run').mkdir()
    found = {r.name: r for r in discover_runs(runs)}
    assert set(found) == {'a_final', 'b_conf_marginal', 'c_orphan'}
    assert found['a_final'].weights_run == base and not found['a_final'].reuses_weights
    assert found['b_conf_marginal'].weights_run == base and found['b_conf_marginal'].reuses_weights
    assert found['b_conf_marginal'].grouping == 'marginal' and math.isclose(found['b_conf_marginal'].alpha, 0.1)
    assert not found['c_orphan'].has_weights
    assert found['a_final'].seeds == (42, 1337)


def test_read_metadata(tmp_path):
    pd = pytest.importorskip('pandas')
    pytest.importorskip('openpyxl')
    path = tmp_path / 'Metadata.xlsx'
    pd.DataFrame(
        {
            'Mapped Image Stem': ['JP_SYN_P0001_20200101_11', 'JP_SYN_P0002_20200101_12'],
            'isRA': [1, None],
            'Sex': ['F', None],
            'Age': [60.5, None],
            'Center': ['SYN', None],
        }
    ).to_excel(path, index=False)
    md = read_metadata(path)
    assert md['JP_SYN_P0001_20200101_11'].sex == 'F' and md['JP_SYN_P0001_20200101_11'].is_ra is True
    assert md['JP_SYN_P0002_20200101_12'].age is None and md['JP_SYN_P0002_20200101_12'].is_ra is None
    assert read_metadata(tmp_path / 'missing.xlsx') == {}
