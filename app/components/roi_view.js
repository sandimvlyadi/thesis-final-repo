// Joint ROI viewer for experts (st.components.v2): zoom, pan, brightness and contrast, all in the browser.
// data = {src, label, size}. Sends nothing back: viewing never changes an answer and never triggers a rerun.
// The settings live in a module-level object, so they survive reruns. Brightness and contrast stay the same from
// joint to joint until the expert presses reset; zoom and pan start again (whole ROI) on every new joint.
const VIEW = { zoom: 1, bright: 100, contrast: 100, cx: 0.5, cy: 0.5, src: null };

export default function (component) {
  const { data, parentElement } = component;
  parentElement.querySelectorAll('.roi-root').forEach((n) => n.remove());
  const root = document.createElement('div');
  root.className = 'roi-root';
  parentElement.appendChild(root);
  if (VIEW.src !== data.src) {
    VIEW.zoom = 1;
    VIEW.cx = 0.5;
    VIEW.cy = 0.5;
    VIEW.src = data.src;
  }

  const canvas = document.createElement('canvas');
  canvas.className = 'roi-canvas';
  canvas.width = data.size || 520;
  canvas.height = data.size || 520;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', data.label || 'ROI');
  root.appendChild(canvas);
  const ctx = canvas.getContext('2d');

  const img = new Image();
  const draw = () => {
    if (!img.complete || !img.naturalWidth) return;
    const w = img.naturalWidth;
    const h = img.naturalHeight;
    const vw = w / VIEW.zoom;
    const vh = h / VIEW.zoom;
    VIEW.cx = Math.min(1 - vw / w / 2, Math.max(vw / w / 2, VIEW.cx));
    VIEW.cy = Math.min(1 - vh / h / 2, Math.max(vh / h / 2, VIEW.cy));
    const sx = VIEW.cx * w - vw / 2;
    const sy = VIEW.cy * h - vh / 2;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.filter = `brightness(${VIEW.bright}%) contrast(${VIEW.contrast}%)`;
    const s = Math.min(canvas.width / vw, canvas.height / vh);
    const dw = vw * s;
    const dh = vh * s;
    ctx.drawImage(img, sx, sy, vw, vh, (canvas.width - dw) / 2, (canvas.height - dh) / 2, dw, dh);
    ctx.filter = 'none';
  };
  img.onload = draw;
  img.src = data.src;

  // drag to pan when zoomed in
  let drag = null;
  canvas.addEventListener('pointerdown', (e) => {
    if (VIEW.zoom <= 1) return;
    drag = { x: e.clientX, y: e.clientY, cx: VIEW.cx, cy: VIEW.cy };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const r = canvas.getBoundingClientRect();
    VIEW.cx = drag.cx - (e.clientX - drag.x) / r.width / VIEW.zoom;
    VIEW.cy = drag.cy - (e.clientY - drag.y) / r.height / VIEW.zoom;
    draw();
  });
  const stop = () => {
    drag = null;
  };
  canvas.addEventListener('pointerup', stop);
  canvas.addEventListener('pointercancel', stop);
  canvas.classList.toggle('zoomed', VIEW.zoom > 1);

  const bar = document.createElement('div');
  bar.className = 'roi-bar';
  const sliders = [];
  const slider = (label, field, min, max, step, unit) => {
    const wrap = document.createElement('label');
    wrap.className = 'roi-ctl';
    const text = document.createElement('span');
    const input = document.createElement('input');
    Object.assign(input, { type: 'range', min, max, step, value: VIEW[field] });
    const show = () => {
      text.textContent = `${label} ${field === 'zoom' ? `${Number(VIEW.zoom).toFixed(2)}×` : `${VIEW[field]}${unit}`}`;
    };
    input.addEventListener('input', () => {
      VIEW[field] = Number(input.value);
      canvas.classList.toggle('zoomed', VIEW.zoom > 1);
      show();
      draw();
    });
    show();
    wrap.append(text, input);
    bar.appendChild(wrap);
    sliders.push([input, field, show]);
  };
  slider('Zoom', 'zoom', 1, 4, 0.25, '');
  slider('Kecerahan', 'bright', 50, 200, 5, '%');
  slider('Kontras', 'contrast', 50, 300, 5, '%');

  const reset = document.createElement('button');
  reset.type = 'button';
  reset.className = 'cp-btn';
  reset.textContent = 'Reset tampilan';
  reset.addEventListener('click', () => {
    Object.assign(VIEW, { zoom: 1, bright: 100, contrast: 100, cx: 0.5, cy: 0.5 });
    for (const [input, field, show] of sliders) {
      input.value = VIEW[field];
      show();
    }
    canvas.classList.remove('zoomed');
    draw();
  });
  bar.appendChild(reset);
  root.appendChild(bar);

  return () => root.remove();
}
