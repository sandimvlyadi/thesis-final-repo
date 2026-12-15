// Prediction view (st.components.v2): the uploaded hand radiograph, its joint boxes appearing and being graded one
// by one, then a hand score; a click on a box opens a callout joined to the box by a leader line.
// data = {id, src, width, height, maxHeight, classes, colors: {grade: [fill, ink]}, total, text: {...},
//         joints: [{joint, x, y, w, h, grade, lo, hi, probs, conf, label, roiFull}]}
// Nothing is sent back to Python: the animation, the selection, the label checkbox and the joint viewer all stay
// in the browser. The
// animation plays once per result id (kept on window so a rerun with the same result does not replay it).
const STATE = (window.__thesisPredict = window.__thesisPredict || { played: new Set(), selected: {}, truth: {} });
const NS = 'http://www.w3.org/2000/svg';

export default function (component) {
  const { data, parentElement } = component;
  parentElement.querySelectorAll('.pv-root').forEach((n) => n.remove());
  const T = data.text;
  const id = data.id;
  const fmt = (x, d = 1) => x.toFixed(d).replace('.', ',');
  const pct = (p) => `${fmt(100 * p, 1)} %`;
  const fill = (s, o) => s.replace(/\{(\w+)\}/g, (_, k) => (k in o ? o[k] : `{${k}}`));
  const color = (g) => data.colors[String(g)] || ['#adb5bd', '#000'];
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const svgEl = (tag, attrs) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    return n;
  };

  // ---------------------------------------------------------------- layout
  const root = el('div', 'pv-root');
  const bar = el('div', 'pv-bar');
  const status = el('div', 'pv-status');
  status.setAttribute('aria-live', 'polite');
  const controls = el('div', 'pv-controls');
  bar.append(status, controls);

  const legend = el('div', 'pv-legend');
  legend.append(el('span', 'pv-legend-title', T.legend));
  for (const g of data.classes) {
    const item = el('span', 'pv-legend-item');
    const sw = el('span', 'pv-swatch');
    sw.style.background = color(g)[0];
    item.append(sw, el('span', null, String(g)));
    legend.append(item);
  }

  const stage = el('div', 'pv-stage');
  const svg = svgEl('svg', {
    viewBox: `0 0 ${data.width} ${data.height}`,
    preserveAspectRatio: 'xMidYMid meet',
    role: 'img',
    'aria-label': T.aria_image,
  });
  svg.classList.add('pv-hand');
  const maxH = data.maxHeight || 760;
  // as tall as maxHeight, but never taller than most of the window, so the callout fits beside it
  const ratio = data.width / data.height;
  svg.style.width = `min(${Math.round(maxH * ratio)}px, calc(78vh * ${ratio.toFixed(4)}))`;
  svg.appendChild(svgEl('image', { href: data.src, width: data.width, height: data.height }));
  const lines = svgEl('svg', {});
  lines.classList.add('pv-lines');
  const card = el('div', 'pv-card');
  card.hidden = true;
  stage.append(svg, lines, card);

  const hint = el('div', 'pv-hint', T.hint);
  hint.hidden = true;
  root.append(bar, legend, stage, hint);
  parentElement.appendChild(root);

  // ---------------------------------------------------------------- boxes
  const unit = Math.max(2, data.width / 300);
  const font = Math.max(16, data.width / 34);
  const boxes = data.joints.map((j) => {
    const g = svgEl('g', { tabindex: '-1', role: 'button', 'aria-label': `${T.joint} ${j.joint}` });
    g.classList.add('pv-box');
    const rect = svgEl('rect', { x: j.x, y: j.y, width: j.w, height: j.h, 'stroke-width': unit });
    const scan = svgEl('rect', { x: j.x, y: j.y, width: j.w, height: Math.max(unit, j.h * 0.14) });
    scan.classList.add('pv-scan');
    const bw = font * 1.25;
    const badge = svgEl('rect', { x: j.x, y: j.y - bw - unit, width: bw, height: bw, rx: unit * 1.5 });
    badge.classList.add('pv-badge');
    const label = svgEl('text', { x: j.x + bw / 2, y: j.y - unit - bw / 2, 'font-size': font });
    label.classList.add('pv-badge-text');
    label.textContent = String(j.grade);
    const code = svgEl('text', { x: j.x + bw + unit * 2, y: j.y - unit - bw / 2, 'font-size': font * 0.8 });
    code.classList.add('pv-code');
    code.textContent = j.joint;
    const title = svgEl('title');
    title.textContent = j.joint;
    g.append(rect, scan, badge, label, code, title);
    svg.appendChild(g);
    return { j, g, rect, scan, badge, label, title };
  });

  function grade(b) {
    const [bg, ink] = color(b.j.grade);
    b.rect.style.stroke = bg;
    b.badge.style.fill = bg;
    b.label.style.fill = ink;
    b.g.classList.add('graded');
    b.title.textContent = `${b.j.joint}: ${T.grade} ${b.j.grade}`;
  }

  // ---------------------------------------------------------------- summary and label toggle
  const truthOn = () => STATE.truth[id] !== false; // on until the user unticks it

  function summary() {
    status.replaceChildren();
    const main = el('span', 'pv-total');
    main.append(el('span', 'pv-total-label', T.total), el('strong', 'pv-total-value', String(data.total)));
    status.append(main);
  }

  // ---------------------------------------------------------------- callout
  // Rows: the predicted grade is filled, the dataset grade (checkbox on) is outlined, the conformal range is a
  // dashed frame around its grades, and grades outside it are dimmed. The checkbox state is kept per result.
  function cardContent(j) {
    card.replaceChildren();
    const head = el('div', 'pv-card-head');
    head.append(el('span', 'pv-card-joint', j.joint));
    const close = el('button', 'pv-close', '×');
    close.type = 'button';
    close.setAttribute('aria-label', T.close);
    close.addEventListener('click', () => shut(true));
    head.append(close);

    const top = el('div', 'pv-card-grade');
    const chip = el('span', 'pv-chip', `${T.grade} ${j.grade}`);
    const [bg, ink] = color(j.grade);
    chip.style.background = bg;
    chip.style.color = ink;
    top.append(chip, el('span', 'pv-conf', pct(j.conf)));
    card.append(head, top);

    const bars = el('div', 'pv-bars');
    const range = el('div', 'pv-range');
    range.title = T.range_title;
    data.classes.forEach((g, k) => {
      const inside = g >= j.lo && g <= j.hi;
      const row = el('div', 'pv-row');
      if (!inside) row.classList.add('out');
      if (g === j.grade) {
        row.classList.add('pred');
        row.style.setProperty('--tint', `${color(g)[0]}33`);
      }
      if (truthOn() && g === j.label) row.classList.add('label');
      row.append(el('span', 'pv-row-grade', String(g)));
      const track = el('span', 'pv-track');
      const bfill = el('span', 'pv-fill');
      bfill.style.width = `${Math.max(0.5, 100 * j.probs[k])}%`;
      bfill.style.background = color(g)[0];
      track.append(bfill);
      row.append(track, el('span', 'pv-row-p', pct(j.probs[k])));
      if (inside) {
        if (!range.parentNode) bars.append(range);
        range.append(row);
      } else bars.append(row);
    });
    card.append(bars);

    const img = el('img', 'pv-roi');
    img.src = j.roiFull;
    img.alt = fill(T.input, { joint: j.joint });
    img.title = T.zoom;
    img.tabIndex = 0;
    img.addEventListener('click', () => zoom(j));
    img.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        zoom(j);
      }
    });
    card.append(img);

    const wrap = el('label', 'pv-toggle');
    const box = el('input');
    box.type = 'checkbox';
    box.checked = truthOn();
    box.addEventListener('change', () => {
      STATE.truth[id] = box.checked;
      open(j.joint, false);
      card.querySelector('.pv-toggle input').focus();
    });
    wrap.append(box, el('span', null, T.truth_toggle));
    card.append(wrap);
  }

  // ---------------------------------------------------------------- joint viewer
  // The joint enlarged over the page at its own resolution (the crop of the radiograph, usually under 200 px), with
  // zoom (wheel, buttons, double click), panning (drag), rotation (90° steps and a slider), flips, brightness,
  // contrast and negative. Display only: the prediction is not touched. A click outside the panel, the × button or
  // Escape closes it.
  const lightbox = el('div', 'pv-zoom');
  lightbox.hidden = true;
  lightbox.addEventListener('click', (e) => {
    if (e.target === lightbox) unzoom();
  });
  root.append(lightbox);

  const view = { s: 1, tx: 0, ty: 0, rot: 0, fx: 1, fy: 1, bright: 100, contrast: 100, invert: false };
  const resetView = () =>
    Object.assign(view, { s: 1, tx: 0, ty: 0, rot: 0, fx: 1, fy: 1, bright: 100, contrast: 100, invert: false });

  function zoom(j) {
    resetView();
    lightbox.replaceChildren();
    const panel = el('div', 'pv-viewer');
    const head = el('div', 'pv-viewer-head');
    head.append(el('span', 'pv-card-joint', j.joint));
    const close = el('button', 'pv-close', '×');
    close.type = 'button';
    close.setAttribute('aria-label', T.close);
    close.addEventListener('click', () => unzoom());
    head.append(close);

    const port = el('div', 'pv-port');
    const img = el('img');
    img.alt = fill(T.input, { joint: j.joint });
    img.draggable = false;
    img.src = j.roiFull;
    smoothed(j.roiFull).then((src) => {
      if (src) img.src = src;
    });
    port.append(img);

    const sliders = {};
    const apply = () => {
      img.style.transform = `translate(${view.tx}px, ${view.ty}px) rotate(${view.rot}deg) scale(${view.s * view.fx}, ${view.s * view.fy})`;
      img.style.filter = `brightness(${view.bright}%) contrast(${view.contrast}%)${view.invert ? ' invert(1)' : ''}`;
      invertBtn.classList.toggle('on', view.invert);
      sliders.rot.value = ((((view.rot + 180) % 360) + 360) % 360) - 180;
      sliders.bright.value = view.bright;
      sliders.contrast.value = view.contrast;
      for (const [k, out] of Object.entries(readouts)) out.textContent = k === 'rot' ? `${sliders.rot.value}°` : `${view[k]} %`;
    };

    const zoomAt = (k, px = 0, py = 0) => {
      const s2 = Math.min(6, Math.max(0.5, view.s * k)); // at 6x a ~170 px crop already shows each pixel ~17x
      const f = s2 / view.s;
      view.tx = px - (px - view.tx) * f;
      view.ty = py - (py - view.ty) * f;
      view.s = s2;
      apply();
    };
    port.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const r = port.getBoundingClientRect();
        zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2);
      },
      { passive: false }
    );
    let drag = null;
    port.addEventListener('pointerdown', (e) => {
      drag = { x: e.clientX, y: e.clientY, tx: view.tx, ty: view.ty };
      port.setPointerCapture(e.pointerId);
      port.classList.add('dragging');
    });
    port.addEventListener('pointermove', (e) => {
      if (!drag) return;
      view.tx = drag.tx + e.clientX - drag.x;
      view.ty = drag.ty + e.clientY - drag.y;
      apply();
    });
    const endDrag = () => {
      drag = null;
      port.classList.remove('dragging');
    };
    port.addEventListener('pointerup', endDrag);
    port.addEventListener('pointercancel', endDrag);
    port.addEventListener('dblclick', () => zoomAt(2));

    const tools = el('div', 'pv-tools');
    const tool = (text, label, fn) => {
      const btn = el('button', 'pv-tool', text);
      btn.type = 'button';
      btn.title = label;
      btn.setAttribute('aria-label', label);
      btn.addEventListener('click', fn);
      tools.append(btn);
      return btn;
    };
    tool('−', T.zoom_out, () => zoomAt(1 / 1.4));
    tool('+', T.zoom_in, () => zoomAt(1.4));
    tool('⟲', T.rot_left, () => {
      view.rot -= 90;
      apply();
    });
    tool('⟳', T.rot_right, () => {
      view.rot += 90;
      apply();
    });
    tool('⇋', T.flip_h, () => {
      view.fx *= -1;
      apply();
    });
    tool('⇵', T.flip_v, () => {
      view.fy *= -1;
      apply();
    });
    const invertBtn = tool('◐', T.invert, () => {
      view.invert = !view.invert;
      apply();
    });
    tool(T.reset, T.reset, () => {
      resetView();
      apply();
    });

    const readouts = {};
    const controls = el('div', 'pv-sliders');
    const slider = (key, label, min, max, step, set) => {
      const wrap = el('label', 'pv-slider');
      const top = el('span', 'pv-slider-top');
      const out = el('span', 'pv-slider-val');
      top.append(el('span', null, label), out);
      const input = el('input');
      input.type = 'range';
      input.min = min;
      input.max = max;
      input.step = step;
      input.addEventListener('input', () => {
        set(Number(input.value));
        apply();
      });
      wrap.append(top, input);
      controls.append(wrap);
      sliders[key] = input;
      readouts[key] = out;
    };
    slider('rot', T.rotation, -180, 180, 1, (v) => {
      view.rot = v;
    });
    slider('bright', T.brightness, 40, 220, 1, (v) => {
      view.bright = v;
    });
    slider('contrast', T.contrast, 40, 300, 1, (v) => {
      view.contrast = v;
    });

    panel.append(head, port, tools, controls);
    lightbox.append(panel);
    lightbox.hidden = false;
    apply();
    close.focus();
  }

  // The crop scaled up 3x once, with the browser's high-quality resampling, so that zooming in looks smooth rather
  // than blocky. It only interpolates: no detail is added beyond the radiograph's own pixels.
  const SMOOTH = new Map();
  function smoothed(src) {
    if (SMOOTH.has(src)) return Promise.resolve(SMOOTH.get(src));
    return new Promise((resolve) => {
      const im = new Image();
      im.onload = () => {
        const k = Math.max(1, Math.min(3, 900 / Math.max(im.width, im.height)));
        const c = document.createElement('canvas');
        c.width = Math.round(im.width * k);
        c.height = Math.round(im.height * k);
        const ctx = c.getContext('2d');
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(im, 0, 0, c.width, c.height);
        const out = c.toDataURL('image/png');
        SMOOTH.set(src, out);
        resolve(out);
      };
      im.onerror = () => resolve(null);
      im.src = src;
    });
  }

  function unzoom() {
    if (lightbox.hidden) return false;
    lightbox.hidden = true;
    lightbox.replaceChildren();
    card.querySelector('.pv-roi')?.focus();
    return true;
  }

  function place(b) {
    const sr = stage.getBoundingClientRect();
    const br = b.rect.getBoundingClientRect();
    const ir = svg.getBoundingClientRect();
    const cw = card.offsetWidth;
    const ch = card.offsetHeight;
    const bx = br.left - sr.left;
    const by = br.top - sr.top;
    const ix0 = ir.left - sr.left;
    const ix1 = ir.right - sr.left;
    const gap = 36;
    const rightX = Math.max(bx + br.width + gap, ix1 + gap);
    const leftX = Math.min(bx - gap - cw, ix0 - gap - cw);
    const fitsR = rightX + cw <= sr.width - 4;
    const fitsL = leftX >= 4;
    const boxRight = bx + br.width / 2 > (ix0 + ix1) / 2;
    let side;
    if (fitsR && fitsL) side = boxRight ? 'R' : 'L';
    else if (fitsR || fitsL) side = fitsR ? 'R' : 'L';
    else side = sr.width - (bx + br.width) >= bx ? 'R' : 'L';
    let left;
    if (side === 'R') left = fitsR ? rightX : Math.min(bx + br.width + gap, sr.width - cw - 4);
    else left = fitsL ? leftX : Math.max(4, bx - gap - cw);
    const cy = by + br.height / 2;
    const top = Math.min(Math.max(cy - ch / 2, 0), Math.max(0, sr.height - ch));
    card.style.left = `${left}px`;
    card.style.top = `${top}px`;

    lines.setAttribute('viewBox', `0 0 ${sr.width} ${sr.height}`);
    lines.setAttribute('width', sr.width);
    lines.setAttribute('height', sr.height);
    lines.replaceChildren();
    const ax = side === 'R' ? bx + br.width : bx;
    const cx = side === 'R' ? left : left + cw;
    const ty = Math.min(Math.max(cy, top + 18), top + ch - 18);
    const midX = (ax + cx) / 2;
    const stroke = color(b.j.grade)[0];
    const path = svgEl('path', { d: `M ${ax} ${cy} L ${midX} ${cy} L ${midX} ${ty} L ${cx} ${ty}` });
    path.style.stroke = stroke;
    const dot = svgEl('circle', { cx: ax, cy, r: 4 });
    dot.style.fill = stroke;
    lines.append(path, dot);
    card.style.borderColor = stroke;
  }

  let current = null;
  let ready = false;

  function open(joint, focus) {
    const b = boxes.find((x) => x.j.joint === joint);
    if (!b) return;
    boxes.forEach((x) => x.g.classList.toggle('selected', x === b));
    current = b;
    STATE.selected[id] = joint;
    cardContent(b.j);
    card.hidden = false;
    place(b);
    if (focus) card.querySelector('.pv-close').focus();
  }

  function shut(refocus) {
    const was = current;
    boxes.forEach((x) => x.g.classList.remove('selected'));
    current = null;
    delete STATE.selected[id];
    card.hidden = true;
    lines.replaceChildren();
    if (refocus && was) was.g.focus();
  }

  const ro = new ResizeObserver(() => current && place(current));
  ro.observe(stage);
  const onKey = (e) => {
    if (e.key !== 'Escape') return;
    if (!unzoom() && current) shut(true);
  };
  document.addEventListener('keydown', onKey);
  stage.addEventListener('click', (e) => {
    if (!ready || card.contains(e.target)) return;
    const hit = boxes.find((b) => b.g.contains(e.target));
    if (hit) open(hit.j.joint, false);
    else if (current) shut(false);
  });
  boxes.forEach((b) =>
    b.g.addEventListener('keydown', (e) => {
      if (ready && (e.key === 'Enter' || e.key === ' ')) {
        e.preventDefault();
        open(b.j.joint, true);
      }
    })
  );

  // ---------------------------------------------------------------- animation
  let skipped = false;
  let alive = true;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function scan(b, ms) {
    return new Promise((resolve) => {
      const t0 = performance.now();
      const h = Number(b.scan.getAttribute('height'));
      const step = (now) => {
        const f = Math.min(1, (now - t0) / ms);
        b.scan.setAttribute('y', b.j.y + f * (b.j.h - h));
        if (f < 1 && !skipped && alive) requestAnimationFrame(step);
        else resolve();
      };
      requestAnimationFrame(step);
    });
  }

  function finish() {
    if (!alive) return;
    ready = true;
    STATE.played.add(id);
    boxes.forEach((b) => {
      b.g.classList.remove('scanning');
      b.g.classList.add('shown');
      b.g.setAttribute('tabindex', '0');
      grade(b);
    });
    summary();
    controls.replaceChildren();
    hint.hidden = false;
    if (STATE.selected[id]) open(STATE.selected[id], false);
  }

  async function play() {
    const skip = el('button', 'pv-skip', T.skip);
    skip.type = 'button';
    skip.addEventListener('click', () => {
      skipped = true;
    });
    controls.replaceChildren(skip);
    status.textContent = T.status_boxes;
    for (const b of boxes) {
      if (skipped || !alive) return finish();
      b.g.classList.add('shown');
      await sleep(55);
    }
    await sleep(300);
    const n = boxes.length;
    for (let i = 0; i < n; i++) {
      if (skipped || !alive) return finish();
      const b = boxes[i];
      status.textContent = fill(T.status_joint, { joint: b.j.joint, i: i + 1, n });
      b.g.classList.add('scanning');
      await scan(b, 200);
      b.g.classList.remove('scanning');
      grade(b);
    }
    if (skipped || !alive) return finish();
    status.textContent = T.status_cal;
    await sleep(700);
    finish();
  }

  const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (STATE.played.has(id) || still || !boxes.length) finish();
  else play();

  return () => {
    alive = false;
    ro.disconnect();
    document.removeEventListener('keydown', onKey);
    root.remove();
  };
}
