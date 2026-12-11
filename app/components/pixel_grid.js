// Pixel-sharp grey image with overlays, a hover readout and (optionally) click-to-pick (st.components.v2).
// data = {w, h, pixels (base64, row-major uint8), scale, label,
//         overlays: [{x, y, w, h, color, lw, fill}]  (image pixel units),
//         pickable, hint, values (optional base64 little-endian float32, row-major), digits}
// Hover shows "(x, y) = value" (the float value when given, with a decimal comma).
// With pickable, a click sends the trigger value 'picked' = {x, y}.
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  // The function runs again whenever the data changes: drop what an earlier run drew.
  parentElement.querySelectorAll('.px-root').forEach((n) => n.remove());
  const root = document.createElement('div');
  root.className = 'px-root';
  parentElement.appendChild(root);

  const raw = Uint8Array.from(atob(data.pixels), (c) => c.charCodeAt(0));
  const { w, h } = data;
  const scale = Math.max(1, data.scale | 0);
  let values = null;
  if (data.values) {
    const b = Uint8Array.from(atob(data.values), (c) => c.charCodeAt(0));
    values = new Float32Array(b.buffer);
  }
  const fmt = (i) =>
    values ? values[i].toFixed(data.digits ?? 3).replace('.', ',').replace('-', '\u2212') : String(raw[i]);

  const src = document.createElement('canvas');
  src.width = w;
  src.height = h;
  const sctx = src.getContext('2d');
  const im = sctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const v = raw[i];
    im.data[4 * i] = v;
    im.data[4 * i + 1] = v;
    im.data[4 * i + 2] = v;
    im.data[4 * i + 3] = 255;
  }
  sctx.putImageData(im, 0, 0);

  const canvas = document.createElement('canvas');
  canvas.width = w * scale;
  canvas.height = h * scale;
  canvas.className = 'px-canvas' + (data.pickable ? ' pickable' : '');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', data.label || 'Gambar');
  const ctx = canvas.getContext('2d');

  const readout = document.createElement('div');
  readout.className = 'px-readout';
  const idle = data.hint || 'Arahkan kursor ke gambar untuk melihat nilai piksel.';
  readout.textContent = idle;

  const draw = (hover) => {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(src, 0, 0, w * scale, h * scale);
    for (const o of data.overlays || []) {
      if (o.fill) {
        ctx.fillStyle = o.fill;
        ctx.fillRect(o.x * scale, o.y * scale, o.w * scale, o.h * scale);
      }
      if (o.color) {
        const lw = o.lw || 2;
        ctx.lineWidth = lw;
        ctx.strokeStyle = o.color;
        ctx.strokeRect(o.x * scale + lw / 2, o.y * scale + lw / 2, o.w * scale - lw, o.h * scale - lw);
      }
    }
    if (hover) {
      ctx.lineWidth = 1;
      ctx.strokeStyle = '#74c0fc';
      ctx.strokeRect(hover.x * scale + 0.5, hover.y * scale + 0.5, scale - 1, scale - 1);
    }
  };
  const at = (e) => {
    const r = canvas.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * w);
    const y = Math.floor(((e.clientY - r.top) / r.height) * h);
    return x >= 0 && y >= 0 && x < w && y < h ? { x, y } : null;
  };
  canvas.addEventListener('mousemove', (e) => {
    const p = at(e);
    if (!p) return;
    draw(p);
    readout.textContent = `(x = ${p.x}, y = ${p.y}) = ${fmt(p.y * w + p.x)}`;
  });
  canvas.addEventListener('mouseleave', () => {
    draw(null);
    readout.textContent = idle;
  });
  if (data.pickable) {
    canvas.addEventListener('click', (e) => {
      const p = at(e);
      if (p) setTriggerValue('picked', p);
    });
  }

  draw(null);
  root.appendChild(canvas);
  root.appendChild(readout);
  return () => root.remove();
}
