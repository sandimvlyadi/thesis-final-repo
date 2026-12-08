#!/usr/bin/env python3
"""Digests of augmented images, to compare augmentation output between machines (e.g. ARM vs x86).

Input = training ROIs after the ``x86`` resize (bit-identical on every machine). For every step of the preset
(with p forced to 1) and for the whole preset, image i is augmented with ``A.Compose(seed)`` sequentially in
the main process. Output JSON: a combined digest per variant + per-sample digests (to count differences).

    uv run python scripts/aug_digest.py --out aug_a.json [--n 256] [--preset strong] [--seed 42]
    uv run python scripts/aug_digest.py --compare aug_a.json aug_b.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def digests(n: int, preset: str, seed: int) -> dict:
    import numpy as np
    from omegaconf import OmegaConf

    from thesis_final.config import compose
    from thesis_final.data.dataset import load_split
    from thesis_final.data.transforms import build_augment, read_roi
    from thesis_final.env import collect_env
    from thesis_final.paths import expand_path

    cfg = compose([f'augment={preset}', 'preprocess.resize_impl=x86'])
    records = load_split(cfg, 'train')
    idx = np.linspace(0, len(records) - 1, n).astype(int)  # spread over all patients/joints
    imgs = [read_roi(records[i]['img_path'], cfg.backbone.input_size, 'stretch', 'x86') for i in idx]
    aug = OmegaConf.to_container(cfg.augment, resolve=True)
    variants = {f'only_{s["name"]}': {'steps': [dict(copy.deepcopy(s), p=1.0)]} for s in aug['steps']}
    variants['preset'] = aug
    out = {
        'n': n,
        'preset': preset,
        'seed': seed,
        'data_root': str(expand_path(cfg.profile.data_root)),
        'input': hashlib.sha256(b''.join(hashlib.sha256(im.tobytes()).digest() for im in imgs)).hexdigest(),
        'env': {
            k: v
            for k, v in collect_env().items()
            if k in ('platform', 'machine', 'python', 'albumentations', 'cv2', 'numpy')
        },
        'variants': {},
    }
    for name, spec in variants.items():
        t = build_augment(spec, seed)
        per = [hashlib.sha256(t(image=im)['image'].tobytes()).hexdigest() for im in imgs]
        out['variants'][name] = {'digest': hashlib.sha256(''.join(per).encode()).hexdigest(), 'per_sample': per}
    return out


def compare(a: dict, b: dict) -> None:
    print(f'resized inputs identical: {a["input"] == b["input"]}')
    for name in a['variants']:
        pa, pb = a['variants'][name]['per_sample'], b['variants'][name]['per_sample']
        same = sum(x == y for x, y in zip(pa, pb))
        print(f'{name:28s} {same}/{len(pa)} samples identical')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out')
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--preset', default='strong')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--compare', nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*(json.loads(Path(p).read_text()) for p in a.compare))
        return 0
    res = digests(a.n, a.preset, a.seed)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print({k: v['digest'][:16] for k, v in res['variants'].items()})
    return 0


if __name__ == '__main__':
    sys.exit(main())
