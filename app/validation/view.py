"""Small HTML pieces of the expert page (legend, score cards, probability bars), built as strings so they can be
tested without Streamlit. Colours match the joint frames of ``components/hand_view``."""

from __future__ import annotations

from html import escape

TONES = {
    'neutral': '#adb5bd',
    'green': '#51cf66',
    'blue': '#4dabf7',
    'yellow': '#fcc419',
    'red': '#ff6b6b',
    'muted': 'rgba(134, 142, 150, 0.55)',
}
_FONT = 'font-family: inherit;'


def _swatch(tone: str) -> str:
    return (
        f'<span style="display:inline-block;width:12px;height:12px;border:2px solid {TONES[tone]};'
        'border-radius:2px;vertical-align:-1px;margin-right:5px"></span>'
    )


def legend(items: tuple[tuple[str, str], ...], marks: tuple[tuple[str, str], ...] = ()) -> str:
    """One line: a coloured square per frame colour, then text marks such as ≠ and ✓."""
    parts = [f'<span style="white-space:nowrap">{_swatch(tone)}{escape(text)}</span>' for tone, text in items]
    parts += [f'<span style="white-space:nowrap"><b>{escape(m)}</b> {escape(text)}</span>' for m, text in marks]
    return (
        f'<div style="{_FONT}font-size:0.85rem;opacity:0.85;display:flex;flex-wrap:wrap;gap:4px 16px">'
        + ''.join(parts)
        + '</div>'
    )


def _badge(text: str, tone: str) -> str:
    c = TONES[tone]
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;border:1px solid {c};'
        f'color:{c};font-size:0.85rem;font-weight:600;margin:0 6px 4px 0">{escape(text)}</span>'
    )


def _card(label: str, value: str, sub: str, tone: str | None) -> str:
    border = f'2px solid {TONES[tone]}' if tone else '1px solid rgba(134, 142, 150, 0.45)'
    return (
        f'<div style="flex:1;min-width:0;border:{border};border-radius:8px;padding:8px 12px">'
        f'<div style="font-size:0.8rem;opacity:0.75">{escape(label)}</div>'
        f'<div style="font-size:2.1rem;font-weight:700;line-height:1.15">{escape(value)}</div>'
        f'<div style="font-size:0.8rem;opacity:0.75">{escape(sub)}</div></div>'
    )


def score_cards(
    blind: str,
    blind_label: str,
    locked: str,
    model: int,
    model_label: str,
    range_text: str,
    flag: str,
    flag_text: str,
    differs: bool,
    differs_text: str,
    same_text: str,
) -> str:
    """The expert's locked blind score beside the model's grade (framed in the flag colour), then two badges."""
    cards = _card(blind_label, blind, f'🔒 {locked}', None) + _card(model_label, str(model), range_text, flag)
    badges = _badge(flag_text, flag) + (_badge(differs_text, 'red') if differs else _badge(same_text, 'green'))
    return (
        f'<div style="{_FONT}"><div style="display:flex;gap:10px;margin-bottom:8px">{cards}</div>'
        f'<div>{badges}</div></div>'
    )


def prob_bars(
    probs: dict[int, float],
    lo: int,
    hi: int,
    model: int,
    blind: int | None,
    flag: str,
    title: str,
    no_grade_text: str,
    no_grade_help: str,
    model_mark: str,
    you_mark: str,
    grades: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
) -> str:
    """Horizontal bars per grade 0-5: in-range grades in the flag colour, others grey; a grade the model lacks gets a
    note instead of a bar. The model's grade is bold and marked, and so is the expert's blind score."""
    rows = []
    for g in grades:
        marks = []
        if g == model:
            marks.append(f'● {escape(model_mark)}')
        if blind is not None and g == blind:
            marks.append(f'◀ {escape(you_mark)}')
        mark = f'<span style="width:7.5em;font-size:0.8rem;font-weight:600">{" ".join(marks)}</span>'
        weight = '700' if g == model else '400'
        if g not in probs:
            body = (
                f'<span style="flex:1;font-size:0.8rem;font-style:italic;opacity:0.6" title="{escape(no_grade_help)}">'
                f'{escape(no_grade_text)}</span><span style="width:4em"></span>'
            )
        else:
            p = probs[g]
            tone = flag if lo <= g <= hi else 'muted'
            body = (
                '<span style="flex:1;height:12px;border-radius:6px;background:rgba(134,142,150,0.18);overflow:hidden">'
                f'<span style="display:block;height:100%;width:{max(p, 0.0) * 100:.1f}%;background:{TONES[tone]}">'
                '</span></span>'
                f'<span style="width:4em;text-align:right;font-variant-numeric:tabular-nums">{p * 100:.1f}%</span>'
            )
        rows.append(
            f'<div style="display:flex;align-items:center;gap:10px;font-weight:{weight};margin:3px 0">'
            f'<span style="width:1.2em;text-align:right">{g}</span>{body}{mark}</div>'
        )
    return (
        f'<div style="{_FONT}font-size:0.9rem"><div style="font-size:0.85rem;opacity:0.75;margin-bottom:4px">'
        f'{escape(title)}</div>{"".join(rows)}</div>'
    )
