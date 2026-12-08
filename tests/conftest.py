"""Shared fixtures: a small synthetic dataset in the RAM-H1200 layout, so that the pipeline can be tested
end to end without the real data. Tests that need the real dataset are skipped when it is absent."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
for _var in (
    'RAM_H1200_ROOT',
    'THESIS_FINAL_REMOTE',
    'RCLONE_CONF',
    'THESIS_FINAL_TZ',
):  # tests use the profile defaults
    os.environ.pop(_var, None)

JOINTS = ['R', 'U', 'IP', 'L', 'MCP-T', 'MCP-I', 'MCP-M', 'MCP-R', 'MCP-S', 'CMC-T',
          'PIP-I', 'PIP-M', 'PIP-R', 'PIP-S', 'S', 'Tm']  # fmt: skip
GRADES = [0, 1, 2, 3, 5]
SYNTHETIC_PATIENTS = {'train': 6, 'val': 4, 'test': 4}  # one hand (16 joints) per patient


def make_dataset(root: Path, patients: dict[str, int] = SYNTHETIC_PATIENTS, seed: int = 0) -> dict[str, int]:
    """Write a synthetic BE dataset (PNG ROIs of varying size, every grade present in every split)."""
    rng = np.random.default_rng(seed)
    counts, offset = {}, 0
    for split, n in patients.items():
        d = root / split
        d.mkdir(parents=True)
        ann = {}
        for p in range(offset, offset + n):
            case = f'JP_SYN_P{p:04d}_20200101_{p}_{"LR"[p % 2]}'
            (d / case).mkdir()
            scores = {}
            for j, joint in enumerate(JOINTS):
                grade = GRADES[(p + j) % 5] if j < 5 else int(rng.choice(GRADES, p=[0.6, 0.2, 0.1, 0.05, 0.05]))
                h, w = int(rng.integers(40, 90)), int(rng.integers(40, 90))
                img = rng.normal(90 + 30 * GRADES.index(grade), 25, (h, w)).clip(0, 255).astype(np.uint8)
                cv2.imwrite(str(d / case / f'{joint}.png'), img)
                scores[f'BE_{joint}'] = grade
            ann[f'{case}.bmp'] = scores
        (d / '_annotation_be_scores.json').write_text(json.dumps(ann))
        counts[split] = n * len(JOINTS)
        offset += n
    return counts


@pytest.fixture(scope='session')
def synthetic_data(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp('synthetic_ramh1200')
    make_dataset(root)
    return root


def synthetic_overrides(data_root: Path, runs_root: Path | None = None, seeds: str = '[42]') -> list[str]:
    """Configuration overrides for fast CPU runs on the synthetic dataset."""
    out = [
        'profile=local',
        f'profile.data_root={data_root}',
        'profile.workers=0',
        *(f'data.expected_counts.{s}={n * len(JOINTS)}' for s, n in SYNTHETIC_PATIENTS.items()),
        'backbone.pretrained=none',  # no download
        'backbone.input_size=64',
        'train.epochs=1',
        'train.min_steps=0',
        'train.workers=0',
        f'run.seeds={seeds}',
    ]
    if runs_root is not None:
        out.append(f'profile.runs_root={runs_root}')
    return out


@pytest.fixture(scope='session')
def real_data_cfg():
    """Configuration for the real RAM-H1200 data (profile local); skips when the data is not present."""
    from thesis_final.config import compose
    from thesis_final.paths import expand_path

    cfg = compose(['profile=local'])
    if not (expand_path(cfg.profile.data_root) / 'val' / cfg.data.annotation_file).is_file():
        pytest.skip('the RAM-H1200 dataset is not available on this machine (see README, Data)')
    return cfg
