"""Page helpers: number formatting, windows around the selected position, feature-map display, table rows."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('streamlit')

from steps._net import rows_of, scale_for, to_u8
from ui import fmt_date, num, span, tex, window


def test_indonesian_numbers():
    assert num(1234.5678, 2) == '1234,57'
    assert num(-0.25, 1) == '−0,2'  # round half to even, minus sign
    assert num(3.0, 0) == '3'
    assert tex(0.125, 3) == '0{,}125'
    assert fmt_date('20210415') == '15-04-2021'
    assert fmt_date('unknown') == 'unknown'


@pytest.mark.parametrize('size', [5, 7, 56, 224])
def test_span_stays_inside_and_contains_the_centre(size):
    for n in (1, 2, 5, 10, 300):
        for c in range(size):
            a, b = span(c, n, size)
            assert 0 <= a < b <= size and b - a == min(n, size)
            assert a <= c < b
    assert window(0, 2, 224) == (0, 5) and window(223, 2, 224) == (219, 224) and window(100, 2, 224) == (98, 103)
    assert span(10, 4, 224) == (9, 13)  # even: one more after the centre


def test_to_u8_and_scale():
    m = np.array([[-1.0, 0.0], [1.0, 3.0]], np.float32)
    assert to_u8(m).tolist() == [[0, 64], [128, 255]]
    assert to_u8(np.full((3, 3), 2.0)).max() == 0  # a flat map is shown black, not divided by zero
    assert scale_for(224) == 2 and scale_for(7) == 63 and scale_for(1000) == 1


def test_rows_of_marks_padding_and_picking():
    m = np.arange(9, dtype=np.float32).reshape(3, 3)
    rows = rows_of(m, range(-1, 2), range(1, 4), 0)
    assert [r['label'] for r in rows] == ['-1', '0', '1']
    assert all(c['c'] == 'pad' and c['t'] == '0' and 'r' not in c for c in rows[0]['cells'])  # above the map
    assert rows[1]['cells'][0] == {'t': '1', 'c': '', 'r': 0, 'k': 1}
    assert rows[2]['cells'][2]['c'] == 'pad'  # right of the map
    custom = rows_of(m, range(2), range(2), 1, cls=lambda r, k: 'used', pad=lambda r, k: r == k)
    assert custom[0]['cells'][0]['c'] == 'pad' and custom[0]['cells'][1] == {'t': '1,0', 'c': 'used', 'r': 0, 'k': 1}
