"""HTML pieces of the expert page: what each shows, and that text is escaped."""

from __future__ import annotations

from validation import view


def _bars(**kw):
    args = {
        'probs': {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.15, 5: 0.25},
        'lo': 1,
        'hi': 3,
        'model': 2,
        'blind': 0,
        'flag': 'yellow',
        'title': 'P',
        'no_grade_text': 'tidak ada',
        'no_grade_help': 'h',
        'model_mark': 'model',
        'you_mark': 'Anda',
    }
    return view.prob_bars(**(args | kw))


def test_bars_colour_the_range_and_mark_model_and_expert():
    out = _bars()
    rows = out.split('<div style="display:flex;align-items:center')[1:]
    assert len(rows) == 6  # grades 0-5, grade 4 as a note
    assert 'tidak ada' in rows[4] and 'width:' not in rows[4].split('tidak ada')[0].split('flex:1')[-1]
    assert view.TONES['yellow'] in rows[1] and view.TONES['yellow'] in rows[3]
    assert view.TONES['yellow'] not in rows[0] and view.TONES['yellow'] not in rows[5]
    assert '● model' in rows[2] and 'font-weight:700' in rows[2]
    assert '◀ Anda' in rows[0]


def test_bars_without_blind_score():
    assert '◀' not in _bars(blind=None)


def test_cards_badges_and_escaping():
    out = view.score_cards('0', 'Skor <b>', 'terkunci', 5, 'Grade model', 'rentang 0–5', 'blue', 'Biru', True, '≠', '=')
    assert 'Skor &lt;b&gt;' in out and view.TONES['blue'] in out and view.TONES['red'] in out
    same = view.score_cards('5', 'S', 't', 5, 'G', 'r', 'blue', 'Biru', False, '≠', '= Sama')
    assert '= Sama' in same and view.TONES['red'] not in same


def test_legend_lists_every_item():
    out = view.legend((('blue', 'yakin'), ('yellow', 'cek')), (('≠', 'beda'),))
    assert all(s in out for s in ('yakin', 'cek', '≠', 'beda', view.TONES['blue']))
