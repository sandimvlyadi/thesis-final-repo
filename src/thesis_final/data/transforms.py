"""Stage 1: read a joint ROI, resize, augment, and convert to a tensor.

Default pipeline: read grayscale -> bilinear resize to a square without keeping the aspect ratio
(``stretch``) -> uint8 augmentation (training only) -> ``float32 / 255`` -> ``[1, H, W]``.

**Resizing is not identical across platforms.** ``cv2.resize(INTER_LINEAR)`` on uint8 images uses OpenCV's
generic fixed-point path on x86, but on ARM (e.g. Apple silicon) opencv-python dispatches to a hardware
abstraction layer that rounds differently (about 19% of pixels differ by 1-2 grey levels on RAM-H1200). The
model is sensitive to this (mean |delta logit| about 0.09, 3.3% of argmax decisions change). The default
``resize_impl='x86'`` is therefore a NumPy re-implementation of the x86 generic path: it is bit-identical
to ``cv2.resize`` on x86 and gives the same result on every machine. ``resize_impl='opencv'`` uses the local
OpenCV build instead.
"""

from __future__ import annotations

from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

RESIZE_MODES = ('stretch', 'pad_square')
RESIZE_IMPLS = ('x86', 'opencv')
_COEF_SCALE = 2048  # INTER_RESIZE_COEF_SCALE (11 bits)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pad_to_square(img: np.ndarray, value: int = 0) -> np.ndarray:
    """Constant (black) padding to a square with the image centred; an odd pixel goes to the bottom/right."""
    h, w = img.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=value)


def _linear_coeffs(src: int, dst: int, clamp: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Source indices and fixed-point weights as in OpenCV ``resizeGeneric`` (INTER_LINEAR, 8U)."""
    scale = 1.0 / (dst / src)  # scale_x = 1./inv_scale_x (double)
    f = ((np.arange(dst, dtype=np.float64) + 0.5) * scale - 0.5).astype(np.float32)
    s = np.floor(f).astype(np.int64)  # cvFloor
    f = (f - s.astype(np.float32)).astype(np.float32)  # fx -= sx (float)
    if clamp:  # x axis: at the borders fx = 0
        lo, hi = s < 0, s >= src - 1
        f[lo], s[lo] = 0, 0
        f[hi], s[hi] = 0, src - 1
    c0 = np.rint((np.float32(1) - f) * np.float32(_COEF_SCALE)).astype(np.int64)  # saturate_cast<short>
    c1 = np.rint(f * np.float32(_COEF_SCALE)).astype(np.int64)
    return np.clip(s, 0, src - 1), np.clip(s + 1, 0, src - 1), c0, c1  # y axis: only indices are clamped


def resize_linear_x86(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """``cv2.resize(img, (width, height), INTER_LINEAR)`` for single-channel uint8, exactly as on x86.

    Horizontal pass: ``S[sx]*a0 + S[sx+1]*a1`` (integer, exact). Vertical pass (``VResizeLinearVec_32s8u``):
    ``(mulhi(S0>>4, b0) + mulhi(S1>>4, b1) + 2) >> 2``; the remaining (< 8) columns use ``FixedPtCast``.

    Verified bit-identical to OpenCV on x86 for output widths that are a multiple of 8 (every catalogue backbone
    uses 224). For other widths, OpenCV itself computes the last ``width % 8`` columns differently depending on the
    CPU's SIMD path; this function stays deterministic on every machine but may differ there by 1 grey level.
    """
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError('resize_linear_x86 only supports single-channel uint8 images')
    h, w = img.shape
    xs0, xs1, a0, a1 = _linear_coeffs(w, width, clamp=True)
    ys0, ys1, b0, b1 = _linear_coeffs(h, height, clamp=False)
    im = img.astype(np.int64)
    hor = im[:, xs0] * a0 + im[:, xs1] * a1
    r0, r1, b0, b1 = hor[ys0], hor[ys1], b0[:, None], b1[:, None]
    out = (((r0 >> 4) * b0 >> 16) + ((r1 >> 4) * b1 >> 16) + 2) >> 2
    n_vec = width // 8 * 8
    if n_vec < width:
        out[:, n_vec:] = (b0 * r0[:, n_vec:] + b1 * r1[:, n_vec:] + (1 << 21)) >> 22
    return np.clip(out, 0, 255).astype(np.uint8)


def read_roi(path: str, input_size: int, resize_mode: str = 'stretch', resize_impl: str = 'x86') -> np.ndarray:
    """Grayscale uint8 ROI of shape ``[input_size, input_size]``."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return resize_roi(img, input_size, resize_mode, resize_impl)


def resize_roi(img: np.ndarray, input_size: int, resize_mode: str = 'stretch', resize_impl: str = 'x86') -> np.ndarray:
    """``read_roi`` on an image already in memory (grayscale uint8 ``[H, W]``)."""
    if resize_mode == 'pad_square':
        img = pad_to_square(img)
    elif resize_mode != 'stretch':
        raise ValueError(f'unknown resize_mode {resize_mode!r}; choose one of {RESIZE_MODES}')
    if resize_impl == 'x86':
        return resize_linear_x86(img, input_size, input_size)
    if resize_impl == 'opencv':
        return cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    raise ValueError(f'unknown resize_impl {resize_impl!r}; choose one of {RESIZE_IMPLS}')


def _param(value: Any) -> Any:
    """YAML stores tuples as lists; albumentations expects tuples."""
    return tuple(value) if isinstance(value, list) else value


def build_augment(augment: DictConfig | dict, seed: int | None) -> A.Compose | None:
    """``A.Compose`` from the YAML step list; ``None`` when there are no steps (preset ``none``).

    ``seed`` is the run seed when ``train.seed_aug`` is set, which makes the augmentation stream reproducible.
    """
    aug = OmegaConf.to_container(augment, resolve=True) if isinstance(augment, DictConfig) else augment
    steps = []
    for step in aug['steps']:
        cls = getattr(A, step['name'])
        steps.append(cls(p=step['p'], **{k: _param(v) for k, v in (step.get('params') or {}).items()}))
    return A.Compose(steps, seed=seed) if steps else None


def to_tensor(img: np.ndarray, in_channels: int = 1, normalize: str = 'none') -> torch.Tensor:
    """uint8 ``[H, W]`` -> float32 ``[C, H, W]`` scaled to [0, 1], optionally ImageNet-normalised."""
    t = torch.from_numpy(img.astype(np.float32) / 255.0)[None]
    if in_channels == 3:
        t = t.expand(3, -1, -1).clone()
    elif in_channels != 1:
        raise ValueError(f'in_channels must be 1 or 3, not {in_channels}')
    if normalize == 'imagenet':
        if in_channels != 3:
            raise ValueError('normalize=imagenet requires in_channels=3')
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32)[:, None, None]
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32)[:, None, None]
        t = (t - mean) / std
    elif normalize != 'none':
        raise ValueError(f'unknown normalize {normalize!r}')
    return t
