"""Browser-side widgets (``st.components.v2``): the JavaScript lives next to this file and is passed inline."""

from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

_DIR = Path(__file__).parent

_CSS = """
.hand-root svg { width: 100%; height: auto; display: block; background: #000; border-radius: 6px; }
.hand-root .box { cursor: pointer; outline: none; }
.hand-root .box rect { fill: transparent; }
.hand-root .box text { fill: #fff; font-family: system-ui, sans-serif; font-weight: 600;
  paint-order: stroke; stroke: #000; stroke-width: 3px; pointer-events: none; }
.hand-root .tone-neutral rect { stroke: #adb5bd; }
.hand-root .tone-blue rect { stroke: #4dabf7; }
.hand-root .tone-yellow rect { stroke: #fcc419; }
.hand-root .tone-green rect { stroke: #51cf66; }
.hand-root .box.selected rect { stroke: #ff6b6b; }
.hand-root .box:hover rect, .hand-root .box:focus rect { fill: rgba(255, 255, 255, 0.12); }
.px-root { display: inline-block; max-width: 100%; }
.px-canvas { display: block; max-width: 100%; cursor: crosshair; image-rendering: pixelated;
  border: 1px solid #868e96; }
.px-canvas.pickable { cursor: pointer; }
.px-readout { font-family: ui-monospace, monospace; font-size: 0.85rem; margin-top: 6px; min-height: 1.3em; }
.vg-root { overflow-x: auto; }
table.vg { border-collapse: collapse; font-family: ui-monospace, monospace; font-size: 0.82rem; }
table.vg caption { caption-side: top; text-align: left; font-family: system-ui, sans-serif; font-weight: 600;
  padding-bottom: 4px; }
table.vg th { font-weight: 500; opacity: 0.65; padding: 2px 6px; text-align: center; }
table.vg th.corner { opacity: 0.45; font-size: 0.75rem; }
table.vg td { border: 1px solid rgba(134, 142, 150, 0.45); padding: 3px 7px; text-align: right; min-width: 3.2em; }
table.vg td.pick { cursor: pointer; }
table.vg td.pick:hover, table.vg td.pick:focus { outline: 2px solid #74c0fc; outline-offset: -2px; }
table.vg td.used { background: rgba(77, 171, 247, 0.16); }
table.vg td.sel { background: rgba(255, 107, 107, 0.30); font-weight: 700; }
table.vg td.max { background: rgba(252, 196, 25, 0.35); font-weight: 700; }
table.vg td.pad { opacity: 0.45; font-style: italic; }
table.vg td.zero { opacity: 0.55; }
table.vg td.diff { box-shadow: inset 0 0 0 2px #fcc419; }
table.vg td.muted { opacity: 0.45; }
table.vg th.corner { white-space: nowrap; }
table.vg.compact { font-size: 0.72rem; }
table.vg.compact th { padding: 1px 3px; }
table.vg.compact td { padding: 2px 4px; min-width: 0; }
.cp-canvas { display: block; width: 100%; height: auto; cursor: pointer; }
.cp-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 6px 0 12px; }
.cp-btn { font: 600 0.9rem system-ui, sans-serif; padding: 4px 12px; border-radius: 6px; cursor: pointer;
  border: 1px solid rgba(134, 142, 150, 0.6); background: transparent; color: inherit; }
.cp-btn:hover, .cp-btn:focus { border-color: #4dabf7; }
.cp-speed { font: 0.85rem system-ui, sans-serif; }
.cp-speed select { font: inherit; color: inherit; background: transparent; border: 1px solid rgba(134, 142, 150, 0.6);
  border-radius: 6px; padding: 3px 6px; }
.cp-where { font: 0.85rem ui-monospace, monospace; opacity: 0.8; }
.cp-tables { display: flex; flex-wrap: nowrap; gap: 18px; align-items: flex-start; overflow-x: auto; }
.cp-tables table.vg caption { white-space: nowrap; }
.cp-tables th.cp-front { color: #fcc419; font-weight: 700; opacity: 1; }
.cp-sum { font: 0.85rem ui-monospace, monospace; margin-top: 10px; line-height: 1.6; }
.roi-root { max-width: 560px; }
.roi-canvas { display: block; width: 100%; height: auto; background: #000; border-radius: 6px; touch-action: none; }
.roi-canvas.zoomed { cursor: grab; }
.roi-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; margin: 8px 0 4px; }
.roi-ctl { display: flex; flex-direction: column; font: 0.8rem system-ui, sans-serif; gap: 2px; }
.roi-ctl input { width: 120px; }
.roi-cam span:first-child { display: flex; align-items: center; gap: 4px; }
.roi-cam input[type=checkbox] { width: auto; margin: 0; }
.roi-cam-scale { display: flex; align-items: center; gap: 5px; font-size: 0.72rem; opacity: 0.85; }
.roi-cam-ramp { display: inline-block; width: 72px; height: 9px; border-radius: 2px; }
.tiles-root { display: grid; gap: 12px; }
.tile { position: relative; margin: 0; outline: none; }
.tile img { display: block; width: 100%; height: auto; border-radius: 4px; }
.tile-tip { position: absolute; left: 0; right: 0; bottom: 0; padding: 8px 10px; border-radius: 0 0 4px 4px;
  background: rgba(14, 17, 23, 0.88); color: #f1f3f5; font: 13px/1.45 system-ui, sans-serif;
  opacity: 0; transition: opacity 0.12s; pointer-events: none; }
.tile:hover .tile-tip, .tile:focus .tile-tip { opacity: 1; }
.tile:focus img { outline: 2px solid #74c0fc; outline-offset: 2px; }
"""

_hand = st.components.v2.component(
    'thesis_app.hand_view', css=_CSS, js=(_DIR / 'hand_view.js').read_text(encoding='utf-8')
)
_pixels = st.components.v2.component(
    'thesis_app.pixel_grid', css=_CSS, js=(_DIR / 'pixel_grid.js').read_text(encoding='utf-8')
)
_tiles = st.components.v2.component(
    'thesis_app.image_tiles', css=_CSS, js=(_DIR / 'image_tiles.js').read_text(encoding='utf-8')
)
_slide = st.components.v2.component(
    'thesis_app.slide_player', css=_CSS, js=(_DIR / 'slide_player.js').read_text(encoding='utf-8')
)
_roi = st.components.v2.component(
    'thesis_app.roi_view', css=_CSS, js=(_DIR / 'roi_view.js').read_text(encoding='utf-8')
)
_activity = st.components.v2.component('thesis_app.activity', js=(_DIR / 'activity.js').read_text(encoding='utf-8'))
_tour = st.components.v2.component('thesis_app.tour', js=(_DIR / 'tour.js').read_text(encoding='utf-8'))
_redirect = st.components.v2.component('thesis_app.redirect', js=(_DIR / 'redirect.js').read_text(encoding='utf-8'))
_values = st.components.v2.component(
    'thesis_app.value_grid', css=_CSS, js=(_DIR / 'value_grid.js').read_text(encoding='utf-8')
)


def png_data_url(img: np.ndarray) -> str:
    ok, buf = cv2.imencode('.png', img)
    if not ok:
        raise ValueError('PNG encoding failed')
    return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode()


def hand_view(
    key: str,
    image: np.ndarray,
    boxes: list[dict],
    selected: str | None,
    on_click: Callable[[], None],
    max_side: int = 1100,
    max_height: int = 720,
) -> None:
    """Hand radiograph with joint boxes in original pixel coordinates. The image is sent downscaled; the boxes keep
    their coordinates because the SVG viewBox is the original size."""
    h, w = image.shape[:2]
    f = min(1.0, max_side / max(h, w))
    small = image if f == 1.0 else cv2.resize(image, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    _hand(
        key=key,
        data={
            'src': png_data_url(small),
            'width': w,
            'height': h,
            'boxes': boxes,
            'selected': selected,
            'maxHeight': max_height,
        },
        on_clicked_change=on_click,
    )


def roi_view(
    key: str, image: np.ndarray, label: str, size: int = 520, cam: np.ndarray | None = None, cam_label: str = ''
) -> None:
    """Joint ROI with zoom, pan, brightness and contrast handled in the browser (no reruns, nothing sent back).
    ``cam``: optional small map (e.g. 7x7) shown as a switchable blocky overlay, min-max scaled to 0..1 here."""
    data = {'src': png_data_url(image), 'label': label, 'size': size}
    if cam is not None:
        lo, hi = float(cam.min()), float(cam.max())
        grid = np.zeros_like(cam, dtype=float) if hi <= lo else (cam - lo) / (hi - lo)
        data['cam'] = {'grid': np.round(grid, 4).tolist(), 'label': cam_label}
    _roi(key=key, data=data)


def activity(key: str, url: str, token: str, hand_id: int | None, phase: int | None, joint: str | None) -> None:
    """Invisible: posts activity signals for the open hand (see components/activity.js)."""
    _activity(key=key, data={'url': url, 'token': token, 'hand_id': hand_id, 'phase': phase, 'joint': joint})


def trigger_value(key: str, name: str):
    """Trigger value ``name`` of the component with ``key``, for use inside its callback."""
    state = st.session_state.get(key)
    if state is None:
        return None
    return state.get(name) if hasattr(state, 'get') else getattr(state, name, None)


def clicked_value(key: str) -> str | None:
    return trigger_value(key, 'clicked')


def pixel_grid(
    key: str,
    image: np.ndarray,
    scale: int,
    label: str,
    overlays: list[dict] | None = None,
    on_pick: Callable[[], None] | None = None,
    hint: str | None = None,
    values: np.ndarray | None = None,
    digits: int = 3,
) -> None:
    """Grey uint8 image drawn pixel-sharp at an integer ``scale``, with rectangle ``overlays`` in image pixels
    (``x, y, w, h, color, lw, fill``). With ``on_pick`` a click sends ``picked = {x, y}``. ``values`` (same shape,
    float) replaces the grey level in the hover readout, shown with ``digits`` decimals."""
    img = np.ascontiguousarray(image, dtype=np.uint8)
    kwargs = {'on_picked_change': on_pick} if on_pick else {}
    vals = None
    if values is not None:
        vals = base64.b64encode(np.ascontiguousarray(values, dtype='<f4').tobytes()).decode()
    _pixels(
        key=key,
        data={
            'w': int(img.shape[1]),
            'h': int(img.shape[0]),
            'pixels': base64.b64encode(img.tobytes()).decode(),
            'scale': int(scale),
            'label': label,
            'overlays': overlays or [],
            'pickable': on_pick is not None,
            'hint': hint,
            'values': vals,
            'digits': int(digits),
        },
        **kwargs,
    )


def value_grid(
    key: str,
    cols: list[str],
    rows: list[dict],
    caption: str | None = None,
    corner: str = '',
    on_pick: Callable[[], None] | None = None,
    compact: bool = False,
) -> None:
    """Table of numbers. ``rows`` = ``[{label, cells: [{t, c, tip, r, k}]}]``; with ``on_pick`` a click on a cell
    that has ``r``/``k`` sends ``picked = {r, k}``. ``compact``: smaller type, for wide grids."""
    kwargs = {'on_picked_change': on_pick} if on_pick else {}
    _values(
        key=key,
        data={
            'caption': caption,
            'corner': corner,
            'cols': cols,
            'rows': rows,
            'pickable': on_pick is not None,
            'compact': compact,
        },
        **kwargs,
    )


def image_tiles(key: str, tiles: list[tuple[np.ndarray, str, list[str]]], cols: int = 4) -> None:
    """Grid of grey images; each tile's ``lines`` show as a tooltip on hover or focus.

    ``tiles`` = ``(image, alt text, lines)``.
    """
    items = [{'src': png_data_url(im), 'alt': alt, 'lines': lines} for im, alt, lines in tiles]
    _tiles(key=key, data={'cols': cols, 'tiles': items})


def _b64(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def slide_player(
    key: str,
    *,
    op: str,
    inp: np.ndarray,
    front_img: np.ndarray,
    out_values: np.ndarray,
    text: dict[str, str],
    on_pick: Callable[[], None],
    start: int,
    jump_in: int,
    jump_out: int,
    k: int = 1,
    stride: int = 1,
    pad: int = 0,
    in_ch: int | None = None,
    front: int = 0,
    out_img: np.ndarray | None = None,
    out_ch: int = 1,
    channel: int = 0,
    weights: np.ndarray | None = None,
    chain: list[tuple[str, np.ndarray, bool]] | None = None,
    mean_grey: float | None = None,
    digits: int = 4,
    default_speed: int = 4,
) -> None:
    """A sliding-window layer played step by step in the browser (see ``slide_player.js``).

    ``op``: ``conv`` (``weights`` = one filter, ``[nIn, k, k]``), ``max`` or ``mean``. ``inp``: ``[nIn, H, W]`` float32
    (``nIn`` > 1 only for a conv); ``front_img``: the front input plane as uint8; ``in_ch``: planes drawn in the input
    stack (default ``nIn``); ``front``: the plane of ``inp`` shown in front. ``out_values``: the model's own output
    map of the selected ``channel`` (``[1]`` for ``mean``), ``out_img`` its picture. ``chain``: ``(label, map,
    strong)`` rows shown at the cell after the conv. ``start``: the position index to show first. A click or a pause
    sends ``picked = {x, y}``, the input-image pixel of the position (``jump_in``/``jump_out`` pixels per input/output
    cell)."""
    inp = np.asarray(inp, np.float32)
    if inp.ndim == 2:
        inp = inp[None]
    out_values = np.asarray(out_values, np.float32)
    _slide(
        key=key,
        data={
            'op': op,
            'inSize': int(inp.shape[1]),
            'inCh': int(in_ch or inp.shape[0]),
            'nIn': int(inp.shape[0]),
            'front': int(front),
            'frontLabel': int(front),
            'pad': int(pad),
            'k': int(k),
            'stride': int(stride),
            'outSize': int(out_values.shape[0]) if out_values.ndim == 2 else 1,
            'outCh': int(out_ch),
            'channel': int(channel),
            'digits': int(digits),
            'start': int(start),
            'inPixels': _b64(front_img, 'u1'),
            'inValues': _b64(inp, '<f4'),
            'outPixels': _b64(out_img, 'u1') if out_img is not None else None,
            'outValues': _b64(out_values, '<f4'),
            'weights': [] if weights is None else [float(v) for v in np.asarray(weights, np.float32).ravel()],
            'chain': [{'label': lbl, 'values': _b64(m, '<f4'), 'strong': bool(st_)} for lbl, m, st_ in chain or []],
            'meanGrey': mean_grey,
            'jumpIn': int(jump_in),
            'jumpOut': int(jump_out),
            'speedKey': f'spSpeed_{op}',
            'defaultSpeed': int(default_speed),
            'text': text,
        },
        on_picked_change=on_pick,
    )


def tour(key: str, run: str | None, steps: list[dict], buttons: dict, on_end: Callable[[], None]) -> dict | None:
    """First-use guide over the page. ``run``: a new value starts it, None shows nothing. ``steps``: dicts with
    ``target`` (key of an ``st.container``), ``title`` and ``text``. Returns the trigger ``ended`` = {run, step,
    skipped} on the rerun after the guide was closed."""
    res = _tour(key=key, data={'run': run, 'steps': steps, 'buttons': buttons}, on_ended_change=on_end)
    return getattr(res, 'ended', None)


def redirect(key: str, url: str) -> None:
    """Send the browser to ``url`` (a route of this server, e.g. the login page)."""
    _redirect(key=key, data={'url': url})
