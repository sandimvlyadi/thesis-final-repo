// A sliding-window layer played step by step (st.components.v2). Three kinds:
//   conv: a k x k window over every input channel, multiplied with one filter and summed (steps 4 and 7);
//   max:  a k x k window over one channel, its maximum (step 6);
//   mean: every cell of one channel added up and divided by their number (step 8).
// The picture is pseudo-3D: input stack -> filter / operation -> output stack, with the selected channel in front.
// Everything moves in the browser; Streamlit only hears about the position when the player is paused or clicked.
//
// data = {op, inSize, inCh (planes drawn in the input stack), nIn (planes in inValues), front (plane of inValues in
//         front), pad, k, stride, outSize, outCh, channel, digits, start (position index),
//         inPixels (base64 uint8: the front plane), inValues (base64 float32 [nIn, inSize, inSize]),
//         outPixels (base64 uint8 [outSize^2], conv/max), outValues (base64 float32: the model's own results;
//         conv/max: the output map, mean: [1] the channel's mean), weights ([nIn * k * k], conv),
//         chain ([{label, values (base64 float32 [outSize^2]), strong}]: what follows the conv at the cell),
//         jumpIn, jumpOut (input-image pixels between neighbouring input / output cells), speedKey, defaultSpeed,
//         text: {...}}
// Trigger value 'picked' = {x, y}: the input-image pixel of the position (the page's shared position).
const SPEEDS = [1, 2, 5, 20, 100, 500]; // positions per second
const W = 980;
const H = 470;
const TOP = 8; // input channels listed one by one (conv over many channels)

const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const f32 = (s) => new Float32Array(b64(s).buffer);
const sub = (n) => String(n).replace(/\d/g, (d) => '₀₁₂₃₄₅₆₇₈₉'[d]);
const fmt = (v, d) => v.toFixed(d).replace('.', ',').replace('-', '−');
const fill = (s, vars) => Object.entries(vars).reduce((t, [a, b]) => t.replaceAll(`{${a}}`, String(b)), s);

// A flat plane drawn as a parallelogram: plane coordinates (u, v) in [0, n] map to o + u/n * ex + v/n * ey.
function plane(o, ex, ey, n) {
  const at = (u, v) => ({ x: o.x + (u / n) * ex.x + (v / n) * ey.x, y: o.y + (u / n) * ex.y + (v / n) * ey.y });
  const inv = (p) => {
    const det = ex.x * ey.y - ex.y * ey.x;
    const dx = p.x - o.x;
    const dy = p.y - o.y;
    return { u: ((dx * ey.y - dy * ey.x) / det) * n, v: ((ex.x * dy - ex.y * dx) / det) * n };
  };
  return { o, ex, ey, n, at, inv };
}
const shifted = (pl, d) => plane({ x: pl.o.x + d.x, y: pl.o.y + d.y }, pl.ex, pl.ey, pl.n);
const slant = (len) => ({ ex: { x: 0.72 * len, y: 0.17 * len }, ey: { x: 0, y: len } });

function quad(ctx, pl, u0, v0, u1, v1) {
  const pts = [pl.at(u0, v0), pl.at(u1, v0), pl.at(u1, v1), pl.at(u0, v1)];
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let n = 1; n < 4; n++) ctx.lineTo(pts[n].x, pts[n].y);
  ctx.closePath();
  return pts;
}

function drawImageOn(ctx, pl, img, dpr) {
  const n = pl.n;
  ctx.save();
  ctx.setTransform(
    (dpr * pl.ex.x) / n,
    (dpr * pl.ex.y) / n,
    (dpr * pl.ey.x) / n,
    (dpr * pl.ey.y) / n,
    dpr * pl.o.x,
    dpr * pl.o.y,
  );
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}

function greyCanvas(n, colour) {
  const c = document.createElement('canvas');
  c.width = n;
  c.height = n;
  const g = c.getContext('2d');
  const im = g.createImageData(n, n);
  for (let p = 0; p < n * n; p++) {
    const [r, gg, b] = colour(p);
    im.data[4 * p] = r;
    im.data[4 * p + 1] = gg;
    im.data[4 * p + 2] = b;
    im.data[4 * p + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  return { canvas: c, ctx: g, im };
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

// A table of `rows` x `cols` numbers updated in place, plus one last column headed `lastHead` (if given).
function grid(caption, corner, cols, rows, lastHead) {
  const table = el('table', 'vg compact');
  table.appendChild(el('caption', '', caption));
  const head = el('tr');
  head.appendChild(el('th', 'corner', corner));
  const colHeads = [];
  for (let v = 0; v < cols; v++) {
    const th = el('th', '', String(v));
    colHeads.push(th);
    head.appendChild(th);
  }
  if (lastHead) head.appendChild(el('th', '', lastHead));
  table.appendChild(head);
  const cells = [];
  const rowHeads = [];
  const extra = [];
  for (let u = 0; u < rows; u++) {
    const tr = el('tr');
    const th = el('th', '', String(u));
    rowHeads.push(th);
    tr.appendChild(th);
    const row = [];
    for (let v = 0; v < cols; v++) {
      const td = el('td');
      row.push(td);
      tr.appendChild(td);
    }
    cells.push(row);
    if (lastHead) {
      const td = el('td', 'used');
      extra.push(td);
      tr.appendChild(td);
    }
    table.appendChild(tr);
  }
  return { table, cells, rowHeads, colHeads, extra };
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  // The function runs again whenever the data changes: stop and drop what an earlier run started.
  const prev = parentElement.__slidePlayer;
  if (prev) prev.stop();
  parentElement.querySelectorAll('.cp-root').forEach((n) => n.remove());

  const T = data.text;
  const op = data.op;
  const mean = op === 'mean';
  const conv = op === 'conv';
  const { inSize, pad, k, stride, outSize, digits, inCh, nIn, front } = data;
  const area = inSize * inSize;
  const padded = inSize + 2 * pad;
  const inPix = b64(data.inPixels);
  const inVal = f32(data.inValues);
  const outPix = data.outPixels ? b64(data.outPixels) : null;
  const outVal = f32(data.outValues);
  const wts = data.weights || [];
  const kk = k * k;
  const chain = (data.chain || []).map((r) => ({ label: r.label, v: f32(r.values), strong: !!r.strong }));
  const nPos = mean ? area : outSize * outSize;
  const last = nPos - 1;
  const side = mean ? inSize : outSize; // positions run over input cells (mean) or output cells
  const ch = sub(data.channel);

  // ---------------------------------------------------------------- state
  const resume = prev && prev.playing && prev.op === op ? prev.index : null; // keep playing through a channel change
  let index = Math.min(resume ?? data.start, last);
  let playing = resume !== null;
  const speedKey = data.speedKey || 'spSpeed';
  let speedIdx = Number(sessionStorage.getItem(speedKey) ?? data.defaultSpeed);
  if (!(speedIdx >= 0 && speedIdx < SPEEDS.length)) speedIdx = data.defaultSpeed;
  let raf = 0;
  let syncTimer = 0;
  let sent = data.start;

  // ---------------------------------------------------------------- layout
  const root = el('div', 'cp-root');
  parentElement.appendChild(root);
  const canvas = el('canvas', 'cp-canvas');
  const dpr = window.devicePixelRatio || 1;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', T.aria);
  root.appendChild(canvas);
  const ctx = canvas.getContext('2d');

  const bar = el('div', 'cp-bar');
  const btn = (label, aria, fn) => {
    const b = el('button', 'cp-btn', label);
    b.type = 'button';
    b.setAttribute('aria-label', aria);
    b.addEventListener('click', fn);
    bar.appendChild(b);
    return b;
  };
  btn('⏮', T.first, () => go(0, false));
  btn('◀ 1', T.back, () => go(index - 1, false));
  const playBtn = btn('', T.play, () => (playing ? pause() : play()));
  btn('1 ▶', T.next, () => go(index + 1, false));
  const speedLabel = el('label', 'cp-speed', T.speed + ' ');
  const speed = el('select');
  SPEEDS.forEach((s, n) => {
    const o = el('option', '', T.perSecond.replaceAll('{n}', s));
    o.value = String(n);
    speed.appendChild(o);
  });
  speed.value = String(speedIdx);
  speed.addEventListener('change', () => {
    speedIdx = Number(speed.value);
    sessionStorage.setItem(speedKey, String(speedIdx));
  });
  speedLabel.appendChild(speed);
  bar.appendChild(speedLabel);
  const where = el('span', 'cp-where');
  bar.appendChild(where);
  root.appendChild(bar);

  // ---------------------------------------------------------------- tables
  const tables = el('div', 'cp-tables');
  const t = {};
  if (conv && nIn > 1) {
    t.top = grid(fill(T.contrib, { n: TOP }), "c'", 0, TOP + 2, 'Σ');
    t.top.rowHeads[TOP].textContent = fill(T.rest, { n: nIn - TOP });
    t.top.rowHeads[TOP + 1].textContent = T.total;
    t.top.extra[TOP + 1].classList.add('sel');
    t.win = grid(fill(T.window, { k, c: data.frontLabel }), 'y \\ x', k, k, null);
    t.w = grid(fill(T.filterFront, { c: data.channel, f: data.frontLabel }), 'u \\ v', k, k, null);
  } else if (conv) {
    t.win = grid(fill(T.window, { k }), 'y \\ x', k, k, null);
    t.w = grid(fill(T.filter, { c: data.channel }), 'u \\ v', k, k, null);
    t.sums = grid(T.rowSums, 'u', 0, k, 'Σ');
  } else if (op === 'max') {
    t.win = grid(fill(T.window, { k, c: data.channel }), 'y \\ x', k, k, null);
  } else {
    t.map = grid(fill(T.map, { c: data.channel }), 'y \\ x', inSize, inSize, null);
    for (let r = 0; r < inSize; r++) {
      t.map.rowHeads[r].textContent = String(r);
      for (let q = 0; q < inSize; q++) t.map.cells[r][q].textContent = fmt(inVal[r * inSize + q], digits);
    }
  }
  if (chain.length) {
    t.chain = grid(T.chain, '', 0, chain.length, T.chainHead);
    chain.forEach((r, n) => {
      t.chain.rowHeads[n].textContent = r.label;
      if (r.strong) t.chain.extra[n].classList.add('sel');
    });
  }
  for (const name of ['top', 'win', 'w', 'sums', 'map', 'chain']) if (t[name]) tables.appendChild(t[name].table);
  root.appendChild(tables);
  if (t.w) {
    const off = conv && nIn > 1 ? front * kk : 0;
    for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) t.w.cells[u][v].textContent = fmt(wts[off + u * k + v], digits);
  }

  const sum = el('div', 'cp-sum');
  const sumExpr = el('span');
  const sumValue = el('strong');
  sum.append(sumExpr, sumValue);
  root.appendChild(sum);

  // ---------------------------------------------------------------- the picture
  const depth = (n, room) => (n > 1 ? Math.min(2.1, room / (n - 1)) : 0); // one channel further back, in px
  const dirX = 1;
  const dirY = -0.5;
  const Li = 330;
  const pIn = plane({ x: 24, y: 86 }, slant(Li).ex, slant(Li).ey, padded);
  const dIn = depth(inCh, 80);
  const Lf = 84;
  const pF = plane({ x: 408, y: 208 }, slant(Lf).ex, slant(Lf).ey, mean ? 1 : k);
  const dF = conv && nIn > 1 ? Math.min(1.6, 26 / Math.max(1, Math.min(nIn, 17) - 1)) : 0;
  const Lo = mean ? 96 : 250;
  const outOrigin = mean ? { x: 660, y: 230 } : { x: 618, y: 150 };
  const pOut = plane(outOrigin, slant(Lo).ex, slant(Lo).ey, mean ? 1 : outSize);
  const dOut = depth(data.outCh, mean ? 160 : 132);

  const inImg = greyCanvas(padded, (p) => {
    const y = Math.floor(p / padded) - pad;
    const x = (p % padded) - pad;
    if (x < 0 || y < 0 || x >= inSize || y >= inSize) return [59, 66, 82]; // padding
    const g = inPix[y * inSize + x];
    return [g, g, g];
  }).canvas;
  let fImg = null;
  if (conv) {
    const off = nIn > 1 ? front * kk : 0;
    let lo = Infinity;
    let hi = -Infinity;
    for (let p = 0; p < kk; p++) {
      lo = Math.min(lo, wts[off + p]);
      hi = Math.max(hi, wts[off + p]);
    }
    fImg = greyCanvas(k, (p) => {
      const g = hi > lo ? Math.round(((wts[off + p] - lo) / (hi - lo)) * 255) : 0;
      return [g, g, g];
    }).canvas;
  }
  // The output as far as it has been computed (raster order up to the current cell).
  const outN = mean ? 1 : outSize;
  const outC = greyCanvas(outN, () => [21, 24, 29]);
  let shown = -1;
  const setCell = (p, on) => {
    const g = mean ? Math.round(255 * (data.meanGrey ?? 0.5)) : outPix[p];
    const im = outC.im.data;
    im[4 * p] = on ? g : 21;
    im[4 * p + 1] = on ? g : 24;
    im[4 * p + 2] = on ? g : 29;
  };
  const reveal = (upTo) => {
    if (mean) {
      setCell(0, upTo >= last);
    } else if (upTo !== shown) {
      if (upTo > shown) for (let p = shown + 1; p <= upTo; p++) setCell(p, true);
      else for (let p = upTo + 1; p <= shown; p++) setCell(p, false);
      shown = upTo;
    }
    outC.ctx.putImageData(outC.im, 0, 0);
  };

  const label = (text, x, y, colour, size = 13, weight = 600) => {
    ctx.font = `${weight} ${size}px system-ui, sans-serif`;
    ctx.fillStyle = colour;
    ctx.fillText(text, x, y);
  };
  const stack = (front0, n, step) => {
    for (let s = n - 1; s >= 1; s--) {
      const pl = shifted(front0, { x: s * step * dirX, y: s * step * dirY });
      quad(ctx, pl, 0, 0, pl.n, pl.n);
      ctx.fillStyle = '#1d2128';
      ctx.fill();
      ctx.strokeStyle = s % 8 === 0 ? '#6c757d' : '#3a3f47';
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  };

  // ---------------------------------------------------------------- the numbers at one position
  const at = (idx) => {
    const i = Math.floor(idx / side);
    const j = idx % side;
    if (mean) {
      let s = 0;
      for (let p = 0; p <= idx; p++) s += inVal[p];
      return { i, j, s };
    }
    const y0 = i * stride - pad;
    const x0 = j * stride - pad;
    const inside = (y, x) => x >= 0 && y >= 0 && x < inSize && y < inSize;
    if (op === 'max') {
      let best = -Infinity;
      let bu = -1;
      let bv = -1;
      const vals = [];
      for (let u = 0; u < k; u++)
        for (let v = 0; v < k; v++) {
          if (!inside(y0 + u, x0 + v)) continue;
          const a = inVal[(y0 + u) * inSize + x0 + v];
          vals.push(a);
          if (a > best) {
            best = a;
            bu = u;
            bv = v;
          }
        }
      return { i, j, y0, x0, inside, vals, bu, bv };
    }
    const contrib = new Float64Array(nIn);
    const rowSums = new Float64Array(k);
    for (let c = 0; c < nIn; c++) {
      let s = 0;
      for (let u = 0; u < k; u++)
        for (let v = 0; v < k; v++) {
          if (!inside(y0 + u, x0 + v)) continue;
          const prod = inVal[c * area + (y0 + u) * inSize + x0 + v] * wts[c * kk + u * k + v];
          s += prod;
          if (nIn === 1) rowSums[u] += prod;
        }
      contrib[c] = s;
    }
    return { i, j, y0, x0, inside, contrib, rowSums };
  };

  // ---------------------------------------------------------------- drawing
  const draw = () => {
    const a = at(index);
    const { i, j } = a;
    reveal(index);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const ink = getComputedStyle(root).color || '#ccc';

    // input stack, the front plane with its padding ring
    stack(pIn, inCh, dIn);
    drawImageOn(ctx, pIn, inImg, dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.strokeStyle = '#868e96';
    ctx.lineWidth = 1;
    quad(ctx, pIn, 0, 0, padded, padded);
    ctx.stroke();
    if (pad > 0) {
      quad(ctx, pIn, pad, pad, pad + inSize, pad + inSize);
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    label(T.inTitle, 24, 22, ink);
    label(T.inSub, 24, 40, ink, 12, 400);
    if (T.inSub2) label(T.inSub2, 24, 56, ink, 12, 400);

    // filter or operation
    if (conv) {
      if (dF > 0) stack(pF, Math.min(nIn, 17), dF);
      drawImageOn(ctx, pF, fImg, dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    } else {
      quad(ctx, pF, 0, 0, pF.n, pF.n);
      ctx.fillStyle = '#2b3038';
      ctx.fill();
      const c = pF.at(pF.n / 2, pF.n / 2);
      ctx.font = '700 18px system-ui, sans-serif';
      ctx.fillStyle = '#fcc419';
      ctx.textAlign = 'center';
      ctx.fillText(T.midText, c.x, c.y + 6);
      ctx.textAlign = 'start';
    }
    ctx.strokeStyle = '#fcc419';
    ctx.lineWidth = 2;
    const fc = quad(ctx, pF, 0, 0, pF.n, pF.n);
    ctx.stroke();
    label(T.midTitle, 372, 186, ink, 12, 600);

    // output stack, the selected channel in front
    stack(pOut, data.outCh, dOut);
    drawImageOn(ctx, pOut, outC.canvas, dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.strokeStyle = '#868e96';
    ctx.lineWidth = 1;
    quad(ctx, pOut, 0, 0, pOut.n, pOut.n);
    ctx.stroke();
    label(T.outTitle, 618, 22, ink);
    label(T.outSub, 618, 40, ink, 12, 400);

    // the window on the input (a box through every input channel for a conv over many channels)
    const u0 = mean ? j : a.x0 + pad;
    const v0 = mean ? i : a.y0 + pad;
    const kw = mean ? 1 : k;
    ctx.fillStyle = 'rgba(77, 171, 247, 0.25)';
    const win = quad(ctx, pIn, u0, v0, u0 + kw, v0 + kw);
    ctx.fill();
    ctx.strokeStyle = '#4dabf7';
    ctx.lineWidth = 2;
    ctx.stroke();
    if (conv && inCh > 1) {
      const back = shifted(pIn, { x: (inCh - 1) * dIn * dirX, y: (inCh - 1) * dIn * dirY });
      const bw = quad(ctx, back, u0, v0, u0 + kw, v0 + kw);
      ctx.lineWidth = 1;
      ctx.stroke();
      for (let n = 0; n < 4; n++) {
        ctx.beginPath();
        ctx.moveTo(win[n].x, win[n].y);
        ctx.lineTo(bw[n].x, bw[n].y);
        ctx.stroke();
      }
    }
    if (mean) {
      // the cells added so far
      ctx.fillStyle = 'rgba(77, 171, 247, 0.18)';
      for (let p = 0; p < index; p++) {
        quad(ctx, pIn, p % inSize, Math.floor(p / inSize), (p % inSize) + 1, Math.floor(p / inSize) + 1);
        ctx.fill();
      }
    }
    const cellPx = Lo / pOut.n;
    const grow = cellPx < 7 ? (7 / cellPx - 1) / 2 : 0; // tiny cells are drawn larger so they can be seen
    const oi = mean ? 0 : i;
    const oj = mean ? 0 : j;
    const cell = quad(ctx, pOut, oj - grow, oi - grow, oj + 1 + grow, oi + 1 + grow);
    if (cellPx < 7) {
      ctx.fillStyle = 'rgba(255, 107, 107, 0.9)';
      ctx.fill();
    }
    ctx.strokeStyle = '#ff6b6b';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(77, 171, 247, 0.55)';
    for (let n = 0; n < 4; n++) {
      ctx.beginPath();
      ctx.moveTo(win[n].x, win[n].y);
      ctx.lineTo(fc[n].x, fc[n].y);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(255, 107, 107, 0.6)';
    for (let n = 0; n < 4; n++) {
      ctx.beginPath();
      ctx.moveTo(fc[n].x, fc[n].y);
      ctx.lineTo(cell[n].x, cell[n].y);
      ctx.stroke();
    }
    if (conv) label('×', 362, 262, '#4dabf7', 22, 700);
    label(conv ? 'Σ →' : '→', 515, 262, '#ff6b6b', 18, 700);

    writeNumbers(a);
    where.textContent = fill(T.where, { x: j, y: i, n: index + 1, total: last + 1 });
    playBtn.textContent = playing ? T.pauseLabel : T.playLabel;
    playBtn.setAttribute('aria-label', playing ? T.pause : T.play);
  };

  const writeNumbers = (a) => {
    const { i, j } = a;
    const cellIdx = i * outSize + j;
    if (t.chain) chain.forEach((r, n) => (t.chain.extra[n].textContent = fmt(r.v[cellIdx], digits)));
    if (mean) {
      for (let p = 0; p < area; p++) {
        const r = Math.floor(p / inSize);
        const q = p % inSize;
        t.map.cells[r][q].className = p === index ? 'sel' : p < index ? 'used' : '';
      }
      sumExpr.textContent = fill(T.sumMean, { n: index + 1, total: area });
      sumValue.textContent = fmt(a.s, digits);
      if (index >= last) {
        sumExpr.textContent += fill(T.sumMeanDone, { c: ch, n: area, s: fmt(a.s, digits) });
        sumValue.textContent = fmt(outVal[0], digits);
      }
      return;
    }
    const plane0 = conv && nIn > 1 ? front * area : 0;
    for (let u = 0; u < k; u++) {
      if (t.win) t.win.rowHeads[u].textContent = String(a.y0 + u);
      for (let v = 0; v < k; v++) {
        if (u === 0 && t.win) t.win.colHeads[v].textContent = String(a.x0 + v);
        const inside = a.inside(a.y0 + u, a.x0 + v);
        const cellEl = t.win.cells[u][v];
        if (!inside) {
          cellEl.textContent = op === 'max' ? '—' : fmt(0, digits);
          cellEl.className = 'pad';
          continue;
        }
        cellEl.textContent = fmt(inVal[plane0 + (a.y0 + u) * inSize + a.x0 + v], digits);
        cellEl.className = op === 'max' && u === a.bu && v === a.bv ? 'max' : '';
      }
    }
    const z = outVal[cellIdx];
    if (op === 'max') {
      sumExpr.textContent = fill(T.sumMax, { c: ch, x: j, y: i }) + ` = max(${a.vals.map((v) => fmt(v, digits)).join('; ')}) = `;
      sumValue.textContent = fmt(z, digits);
      return;
    }
    if (nIn === 1) {
      for (let u = 0; u < k; u++) {
        t.sums.extra[u].textContent = fmt(a.rowSums[u], digits);
        const terms = [];
        for (let v = 0; v < k; v++) {
          const inside = a.inside(a.y0 + u, a.x0 + v);
          const x = inside ? inVal[(a.y0 + u) * inSize + a.x0 + v] : 0;
          terms.push(`(${fmt(x, digits)} × ${fmt(wts[u * k + v], digits)})`);
        }
        t.sums.extra[u].title = terms.join(' + '); // hover: the k products of this row
      }
      sumExpr.textContent =
        fill(T.sum, { c: ch, x: j, y: i }) + ' = ' + Array.from(a.rowSums, (s) => `(${fmt(s, digits)})`).join(' + ') + ' = ';
      sumValue.textContent = fmt(z, digits);
      return;
    }
    const order = Array.from(a.contrib.keys()).sort((p, q) => Math.abs(a.contrib[q]) - Math.abs(a.contrib[p]));
    let topSum = 0;
    let all = 0;
    for (let n = 0; n < nIn; n++) all += a.contrib[n];
    const parts = [];
    for (let n = 0; n < TOP; n++) {
      const c = order[n];
      topSum += a.contrib[c];
      t.top.rowHeads[n].textContent = String(c);
      t.top.rowHeads[n].className = c === front ? 'cp-front' : '';
      t.top.extra[n].textContent = fmt(a.contrib[c], digits);
      parts.push(`(${fmt(a.contrib[c], digits)})`);
    }
    t.top.extra[TOP].textContent = fmt(all - topSum, digits);
    t.top.extra[TOP + 1].textContent = fmt(all, digits);
    parts.push(`(${fmt(all - topSum, digits)})`);
    sumExpr.textContent = fill(T.sum, { c: ch, x: j, y: i, n: nIn }) + ' = ' + parts.join(' + ') + ' = ';
    sumValue.textContent = fmt(z, digits);
  };

  // ---------------------------------------------------------------- moving
  const pixelOf = (idx) => {
    const i = Math.floor(idx / side);
    const j = idx % side;
    const jump = mean ? data.jumpIn : data.jumpOut;
    return { x: j * jump, y: i * jump };
  };
  const sync = (now) => {
    clearTimeout(syncTimer);
    const send = () => {
      if (index === sent) return;
      sent = index;
      setTriggerValue('picked', pixelOf(index));
    };
    if (now) send();
    else syncTimer = setTimeout(send, 700);
  };
  const go = (n, now) => {
    if (playing) {
      playing = false;
      cancelAnimationFrame(raf);
    }
    index = Math.min(Math.max(n, 0), last);
    draw();
    sync(now);
  };
  let lastTime = 0;
  let carry = 0;
  const tick = (time) => {
    if (!playing) return;
    const dt = lastTime ? (time - lastTime) / 1000 : 0;
    lastTime = time;
    carry += dt * SPEEDS[speedIdx];
    const steps = Math.floor(carry);
    if (steps > 0) {
      carry -= steps;
      index = Math.min(index + steps, last);
      draw();
      if (index >= last) {
        pause();
        return;
      }
    }
    raf = requestAnimationFrame(tick);
  };
  function play() {
    clearTimeout(syncTimer);
    if (index >= last) index = 0;
    playing = true;
    lastTime = 0;
    carry = 1; // the first step at once
    draw();
    raf = requestAnimationFrame(tick);
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(raf);
    draw();
    sync(true);
  }

  canvas.addEventListener('click', (e) => {
    const r = canvas.getBoundingClientRect();
    const p = { x: ((e.clientX - r.left) / r.width) * W, y: ((e.clientY - r.top) / r.height) * H };
    const a = pIn.inv(p);
    if (a.u >= pad && a.v >= pad && a.u < pad + inSize && a.v < pad + inSize) {
      const q = Math.floor(a.u) - pad;
      const rr = Math.floor(a.v) - pad;
      const x = q * data.jumpIn;
      const y = rr * data.jumpIn;
      let n;
      if (mean) n = rr * inSize + q;
      else {
        const half = Math.floor(data.jumpOut / 2);
        const jj = Math.min(Math.floor((x + half) / data.jumpOut), outSize - 1);
        const ii = Math.min(Math.floor((y + half) / data.jumpOut), outSize - 1);
        n = ii * outSize + jj;
      }
      go(n, false);
      clearTimeout(syncTimer);
      sent = index;
      setTriggerValue('picked', { x, y }); // the clicked cell itself
      return;
    }
    if (mean) return;
    const b = pOut.inv(p);
    if (b.u >= 0 && b.v >= 0 && b.u < outSize && b.v < outSize) go(Math.floor(b.v) * outSize + Math.floor(b.u), true);
  });

  draw();
  if (playing) {
    lastTime = 0;
    carry = 0;
    raf = requestAnimationFrame(tick);
  }
  parentElement.__slidePlayer = {
    op,
    get playing() {
      return playing;
    },
    get index() {
      return index;
    },
    stop() {
      playing = false;
      cancelAnimationFrame(raf);
      clearTimeout(syncTimer);
    },
  };
  return () => {
    parentElement.__slidePlayer?.stop();
    root.remove();
  };
}
