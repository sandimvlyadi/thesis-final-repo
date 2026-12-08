"""Environment checks on dummy data, profile detection, and the backbone catalogue contract."""

import json

import pytest

from thesis_final.config import compose
from thesis_final.data.records import load_records, parse_case
from thesis_final.env import check_environment, detect_profile
from thesis_final.models.registry import check_contract

JOINTS = [
    'R',
    'U',
    'IP',
    'L',
    'MCP-T',
    'MCP-I',
    'MCP-M',
    'MCP-R',
    'MCP-S',
    'CMC-T',
    'PIP-I',
    'PIP-M',
    'PIP-R',
    'PIP-S',
    'S',
    'Tm',
]


def _fake_split(root, split, n_cases, joints=JOINTS, ext='.bmp'):
    d = root / split
    d.mkdir(parents=True)
    ann = {}
    for i in range(n_cases):
        case = f'JP_HMCRD_P{i:04d}_20200101_{i}_L'
        (d / case).mkdir()
        for j in joints:
            (d / case / f'{j}{ext}').write_bytes(b'')
        ann[f'{case}.bmp'] = {f'BE_{j}': 0 for j in JOINTS}  # scores for every joint
    (d / '_annotation_be_scores.json').write_text(json.dumps(ann))


def test_parse_case():
    assert parse_case('JP_HMCRD_P0050_20200101_3_R')['patient'] == 'HMCRD_P0050'
    with pytest.raises(ValueError):
        parse_case('bad_name')


def test_records_need_image_and_score(tmp_path):
    _fake_split(tmp_path, 'test', 2, joints=JOINTS[:10])  # 6 joints without an image
    (tmp_path / 'test' / 'JP_HMCRD_P0000_20200101_0_L' / 'R.bmp').unlink()
    (tmp_path / 'test' / 'JP_HMCRD_P0000_20200101_0_L' / 'R.png').write_bytes(b'')  # fallback png
    recs = load_records(tmp_path, 'test', JOINTS)
    assert len(recs) == 20 and recs[0]['img_path'].endswith('R.png')


def _cfg(tmp_path, *extra):
    counts = ['data.expected_counts.train=32', 'data.expected_counts.val=16', 'data.expected_counts.test=16']
    return compose(['profile=local', f'profile.data_root={tmp_path}', *counts, *extra])


def test_check_complete_and_missing_splits(tmp_path):
    _fake_split(tmp_path, 'train', 1)  # 16 of 32 -> incomplete
    _fake_split(tmp_path, 'test', 1)  # complete; val missing
    r = check_environment(_cfg(tmp_path), splits=['test'], contract=False)
    assert r.ok, r.render()
    r = check_environment(_cfg(tmp_path), stage=3, contract=False)
    assert not r.ok and len(r.errors) == 2
    assert r.split_counts == {'train': 16, 'val': None, 'test': 16}


def test_check_smoke_mode_allows_partial_split(tmp_path):
    _fake_split(tmp_path, 'train', 1)
    _fake_split(tmp_path, 'val', 1)
    r = check_environment(_cfg(tmp_path, 'data.limit=4'), stage=3, contract=False)
    assert r.ok, r.render()


def test_check_stage5_needs_no_data(tmp_path):
    r = check_environment(_cfg(tmp_path / 'empty'), stage=5, contract=False)
    assert r.ok, r.render()


def test_check_missing_device_fails(tmp_path):
    import torch

    if torch.cuda.is_available():
        pytest.skip('this machine has CUDA')
    r = check_environment(_cfg(tmp_path, 'profile=gpu'), stage=5, contract=False)
    assert any('cuda' in e for e in r.errors)


@pytest.mark.parametrize('name', ['resnet34', 'convnext_tiny', 'vit_small'])
def test_catalog_contract(name):
    check_contract(compose(['profile=local', f'backbone={name}']).backbone)


def test_contract_other_input_size():
    """The input size is not fixed to 224."""
    b = compose(
        ['profile=local', 'backbone=vit_small', 'backbone.input_size=256', 'backbone.timm_kwargs.img_size=256']
    ).backbone
    check_contract(b)
    check_contract(compose(['profile=local', 'backbone.input_size=320']).backbone)


def test_contract_violation_reported():
    b = compose(['profile=local', 'backbone=vit_small', 'backbone.input_size=256']).backbone
    with pytest.raises(Exception):  # noqa: B017 - any error is fine, as long as it is not silent
        check_contract(b)  # a 224 ViT given 256 without img_size must fail


def tiny_builder(cfg, num_classes, pretrained):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(cfg['in_channels'], 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, num_classes)
    )


def test_custom_backbone_registry():
    """Non-timm model: source=custom, builder=<module>:<function>."""
    c = compose(['profile=local', 'backbone.source=custom', 'backbone.builder=test_env:tiny_builder',
                 'backbone.timm_name=null'])  # fmt: skip
    check_contract(c.backbone)
    from thesis_final.config import ConfigError

    with pytest.raises(ConfigError, match='builder'):
        compose(['profile=local', 'backbone.source=custom', 'backbone.builder=test_env:does_not_exist'])


def test_detect_profile(monkeypatch):
    import torch

    monkeypatch.setenv('COLAB_RELEASE_TAG', 'x')
    assert detect_profile() == 'colab'
    monkeypatch.delenv('COLAB_RELEASE_TAG')
    monkeypatch.delenv('COLAB_GPU', raising=False)
    assert detect_profile() == ('gpu' if torch.cuda.is_available() else 'local')
