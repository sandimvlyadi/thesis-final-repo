"""RAM-H1200 bone-erosion (BE) records.

Layout per split: ``<root>/<split>/_annotation_be_scores.json`` and one folder per hand
``<root>/<split>/<case>/<joint>.bmp`` (or ``.png``). Case names follow
``<country>_<centre>_P<nnnn>_<YYYYMMDD>_<id>_<L|R>``; the patient is ``<centre>_P<nnnn>``.
"""

from __future__ import annotations

import json
from pathlib import Path


def parse_case(name: str) -> dict[str, str]:
    parts = Path(name).stem.split('_')
    if len(parts) != 6 or parts[-1] not in ('L', 'R'):
        raise ValueError(f'Unexpected case name: {name}')
    _, centre, pid, date, _, side = parts
    return {'centre': centre, 'patient': f'{centre}_{pid}', 'date': date, 'side': side}


def load_records(
    root: str | Path,
    split: str,
    joints: list[str],
    annotation_file: str = '_annotation_be_scores.json',
    score_key_prefix: str = 'BE_',
    image_exts: tuple[str, ...] = ('.bmp', '.png'),
) -> list[dict]:
    """One record per (hand, joint) that has both an image **and** a score. Order = JSON order x joint order."""
    split_root = Path(root) / split
    scores = json.loads((split_root / annotation_file).read_text())
    records = []
    for image_name, joint_scores in scores.items():
        case_name = Path(image_name).stem
        case = parse_case(case_name)
        for joint in joints:
            key = f'{score_key_prefix}{joint}'
            if key not in joint_scores:
                continue
            img_path = next(
                (p for ext in image_exts if (p := split_root / case_name / f'{joint}{ext}').exists()),
                None,
            )
            if img_path is None:
                continue
            records.append({
                'img_path': str(img_path),
                'case': case_name,
                **case,
                'joint': joint,
                'score': int(joint_scores[key]),
            })
    return records
