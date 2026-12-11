"""Step 2: how one output pixel of the 224x224 resize is computed from 2x2 source pixels.

Two versions are shown side by side:

- *ideal*: the bilinear formula in real numbers, rounded half up at the end;
- *x86*: the fixed-point arithmetic of ``cv2.resize`` (INTER_LINEAR, uint8) on x86, which is what the pipeline uses
  (``thesis_final.data.transforms.resize_linear_x86``). Its coefficients come from the same helper as the pipeline.

Both use the same source coordinates and border handling: on the x axis a coordinate outside the image gets weight
0 on the second pixel (``clamp``); on the y axis only the indices are clipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from thesis_final.data.transforms import _COEF_SCALE, _linear_coeffs, resize_linear_x86


@dataclass(frozen=True)
class Axis:
    """Source coordinate of one output index along one axis."""

    out: int
    src_size: int
    ratio: float  # src_size / out_size
    f: float  # (out + 0.5) * ratio - 0.5, exact
    s0: int  # first source index (after border handling)
    s1: int  # second source index
    a: float  # weight of s1 in the ideal formula (1 - a for s0)
    c0: int  # fixed-point weight of s0 (scale 2048)
    c1: int  # fixed-point weight of s1
    clamped: bool  # the border rule changed the index or weight


def _axis(src: int, dst: int, i: int, clamp: bool) -> Axis:
    ratio = src / dst
    f = (i + 0.5) * ratio - 0.5
    s = math.floor(f)
    a = f - s
    clamped = False
    if clamp and (s < 0 or s >= src - 1):
        a, s, clamped = 0.0, (0 if s < 0 else src - 1), True
    s0, s1 = min(max(s, 0), src - 1), min(max(s + 1, 0), src - 1)
    clamped = clamped or s0 != s or s1 != s + 1
    xs0, xs1, c0, c1 = _linear_coeffs(src, dst, clamp)
    if (int(xs0[i]), int(xs1[i])) != (s0, s1):
        raise AssertionError('source indices differ from the pipeline')
    return Axis(i, src, ratio, f, s0, s1, a, int(c0[i]), int(c1[i]), clamped)


@dataclass(frozen=True)
class PixelDetail:
    x: Axis
    y: Axis
    src: tuple[int, int, int, int]  # I[y0,x0], I[y0,x1], I[y1,x0], I[y1,x1]
    ideal_real: float
    ideal: int  # rounded half up
    h0: int  # fixed point, horizontal pass, row y0
    h1: int  # row y1
    v0: int  # ((h0 >> 4) * cy0) >> 16
    v1: int  # ((h1 >> 4) * cy1) >> 16
    x86: int  # (v0 + v1 + 2) >> 2, clipped to 0..255
    actual: int  # the pipeline's output pixel


def pixel_detail(src_img: np.ndarray, out: np.ndarray, x: int, y: int) -> PixelDetail:
    """Everything needed to show how ``out[y, x]`` was computed from ``src_img`` (uint8, one channel)."""
    sh, sw = src_img.shape
    oh, ow = out.shape
    ax = _axis(sw, ow, x, clamp=True)
    ay = _axis(sh, oh, y, clamp=False)
    i = src_img.astype(np.int64)
    q = (int(i[ay.s0, ax.s0]), int(i[ay.s0, ax.s1]), int(i[ay.s1, ax.s0]), int(i[ay.s1, ax.s1]))
    top = (1 - ax.a) * q[0] + ax.a * q[1]
    bottom = (1 - ax.a) * q[2] + ax.a * q[3]
    real = (1 - ay.a) * top + ay.a * bottom
    h0 = q[0] * ax.c0 + q[1] * ax.c1
    h1 = q[2] * ax.c0 + q[3] * ax.c1
    v0 = ((h0 >> 4) * ay.c0) >> 16
    v1 = ((h1 >> 4) * ay.c1) >> 16
    x86 = min(max((v0 + v1 + 2) >> 2, 0), 255)
    return PixelDetail(ax, ay, q, real, math.floor(real + 0.5), h0, h1, v0, v1, x86, int(out[y, x]))


def ideal_resize(src_img: np.ndarray, width: int, height: int) -> np.ndarray:
    """The ideal bilinear resize (real arithmetic, same coordinates and borders), rounded half up."""
    sh, sw = src_img.shape

    def coeffs(src: int, dst: int, clamp: bool):
        f = (np.arange(dst) + 0.5) * (src / dst) - 0.5
        s = np.floor(f).astype(np.int64)
        a = f - s
        if clamp:
            lo, hi = s < 0, s >= src - 1
            a[lo | hi] = 0.0
            s[lo], s[hi] = 0, src - 1
        return np.clip(s, 0, src - 1), np.clip(s + 1, 0, src - 1), a

    x0, x1, ax = coeffs(sw, width, True)
    y0, y1, ay = coeffs(sh, height, False)
    im = src_img.astype(np.float64)
    top = im[y0][:, x0] * (1 - ax) + im[y0][:, x1] * ax
    bottom = im[y1][:, x0] * (1 - ax) + im[y1][:, x1] * ax
    return np.floor(top * (1 - ay)[:, None] + bottom * ay[:, None] + 0.5).astype(np.int64)


@dataclass(frozen=True)
class ResizeSummary:
    src_shape: tuple[int, int]
    out_size: int
    factor: float  # out / src (> 1 = enlarged)
    n_pixels: int
    ideal_differs: int  # pixels where the ideal formula differs from the x86 result
    ideal_max_diff: int
    local_cv2_differs: int  # pixels where cv2.resize on this machine differs from the x86 result


def summarize(src_img: np.ndarray, out: np.ndarray) -> ResizeSummary:
    import cv2

    oh, ow = out.shape
    ideal = ideal_resize(src_img, ow, oh)
    local = cv2.resize(src_img, (ow, oh), interpolation=cv2.INTER_LINEAR)
    d = np.abs(ideal - out.astype(np.int64))
    return ResizeSummary(
        src_shape=src_img.shape,
        out_size=ow,
        factor=ow / src_img.shape[1],
        n_pixels=out.size,
        ideal_differs=int((d > 0).sum()),
        ideal_max_diff=int(d.max()),
        local_cv2_differs=int((local != out).sum()),
    )


def resize_x86(src_img: np.ndarray, size: int) -> np.ndarray:
    return resize_linear_x86(src_img, size, size)


def source_index(out_index: int, src_size: int, out_size: int) -> int:
    """The source pixel nearest to the centre of an output pixel (to map a click on the ROI to an output)."""
    return min(max(math.floor((out_index + 0.5) * src_size / out_size), 0), src_size - 1)


def output_index(src_index: int, src_size: int, out_size: int) -> int:
    """The output pixel whose centre is nearest to the centre of a source pixel."""
    return min(max(round((src_index + 0.5) * out_size / src_size - 0.5), 0), out_size - 1)


COEF_SCALE = _COEF_SCALE
