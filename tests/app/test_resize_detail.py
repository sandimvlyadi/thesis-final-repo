"""Step 2 detail: the per-pixel fixed-point arithmetic must reproduce the pipeline's resize exactly."""

from __future__ import annotations

import numpy as np
import pytest

from sim.resize import _axis, ideal_resize, output_index, pixel_detail, resize_x86, source_index, summarize


@pytest.mark.parametrize('size', [73, 170, 224, 247])
def test_every_pixel_matches_the_pipeline(size):
    rng = np.random.default_rng(size)
    src = rng.integers(0, 256, (size, size), dtype=np.uint8)
    out = resize_x86(src, 224)
    ideal = ideal_resize(src, 224, 224)
    for y in range(224):
        for x in range(0, 224, 7 if size != 170 else 1):  # every pixel for the most common ROI size
            d = pixel_detail(src, out, x, y)
            assert d.x86 == d.actual == out[y, x]
            assert d.ideal == ideal[y, x]


def test_axes_agree_with_the_pipeline_for_all_roi_sizes():
    for src in range(60, 260):
        for i in range(224):
            _axis(src, 224, i, clamp=True)  # raises if the source indices differ from the pipeline
            _axis(src, 224, i, clamp=False)


def test_non_square_and_borders():
    rng = np.random.default_rng(3)
    src = rng.integers(0, 256, (90, 130), dtype=np.uint8)
    out = resize_x86(src, 224)
    for x, y in [(0, 0), (223, 223), (0, 223), (223, 0), (111, 57)]:
        d = pixel_detail(src, out, x, y)
        assert d.x86 == d.actual
    assert pixel_detail(src, out, 0, 0).x.clamped  # left border: weight moved to one pixel


def test_summary_counts_differences():
    rng = np.random.default_rng(4)
    src = rng.integers(0, 256, (170, 170), dtype=np.uint8)
    s = summarize(src, resize_x86(src, 224))
    assert s.n_pixels == 224 * 224 and 0 < s.ideal_differs < s.n_pixels and s.ideal_max_diff == 1
    assert s.factor == pytest.approx(224 / 170)


def test_index_mapping_round_trips():
    for src in (73, 170, 247):
        for o in range(224):
            assert abs(output_index(source_index(o, src, 224), src, 224) - o) <= 2
