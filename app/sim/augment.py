"""Step 2.2: training augmentation examples, each with the parameters that were actually applied.

The transforms are built exactly as in training (``thesis_final.data.transforms.build_augment``: same classes, same
``p`` and parameters from the run's config), with albumentations recording what each call applied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import albumentations as A
import numpy as np

from thesis_final.data.transforms import _param


@dataclass
class Example:
    image: np.ndarray
    applied: list[tuple[str, dict[str, float]]] = field(default_factory=list)  # (transform name, readable params)


def _readable(name: str, params: dict[str, Any], shape: tuple[int, int]) -> dict[str, float]:
    """The few numbers that say what a transform did, from albumentations' applied parameters."""
    if 'matrix' in params:  # ShiftScaleRotate / Affine: rotation, scale, and how far the image centre moved
        m = np.asarray(params['matrix'], dtype=float)
        cx, cy = (shape[1] - 1) / 2, (shape[0] - 1) / 2
        nx, ny = m[0] @ (cx, cy, 1), m[1] @ (cx, cy, 1)
        sc = params.get('scale') or {}
        return {
            'rotate': float(params.get('rotate', 0.0)),
            'scale_x': float(sc.get('x', 1.0)),
            'scale_y': float(sc.get('y', 1.0)),
            'dx': float(nx - cx),
            'dy': float(ny - cy),
        }
    if 'alpha' in params and 'beta' in params:  # RandomBrightnessContrast: out = alpha * in + beta
        return {'alpha': float(params['alpha']), 'beta': float(params['beta'])}
    if 'gamma' in params:
        return {'gamma': float(params['gamma'])}
    if 'kernel' in params:  # GaussianBlur: from neighbouring weights, k[c+1] / k[c] = exp(-1 / (2 sigma^2))
        k = np.asarray(params['kernel'], dtype=float).ravel()
        if k.size < 3:  # sigma < 2/7: a one-tap kernel, the image is unchanged
            return {'sigma': 0.0, 'ksize': float(k.size)}
        c = k.size // 2
        return {'sigma': math.sqrt(-0.5 / math.log(k[c + 1] / k[c])), 'ksize': float(k.size)}
    return {}


def examples(img: np.ndarray, steps: list[dict[str, Any]], seed: int, n: int) -> list[Example]:
    """``n`` augmented copies of ``img`` (uint8, one channel) with the applied parameters of each transform."""
    if not steps:
        return []
    transforms = [
        getattr(A, s['name'])(p=s['p'], **{k: _param(v) for k, v in (s.get('params') or {}).items()}) for s in steps
    ]
    aug = A.Compose(transforms, seed=seed, save_applied_params=True)
    out = []
    for _ in range(n):
        r = aug(image=img)
        applied = [(name, _readable(name, p, img.shape[:2])) for name, p in r.get('applied_transforms', [])]
        out.append(Example(r['image'], applied))
    return out
