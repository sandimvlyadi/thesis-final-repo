// Joint ROI viewer for experts (st.components.v2): zoom, pan, brightness and contrast, all in the browser.
// data = {src, label, size, cam}. cam (optional) = {grid: 7x7 values in 0..1, label}: a blocky overlay the expert
// can switch on, drawn cell by cell over the whole ROI (the model sees the ROI stretched to its input). Sends nothing back: viewing never changes an answer and never triggers a rerun.
// The settings live in a module-level object, so they survive reruns. Brightness and contrast stay the same from
// joint to joint until the expert presses reset; zoom and pan start again (whole ROI) on every new joint.
const VIEW = { zoom: 1, bright: 100, contrast: 100, cx: 0.5, cy: 0.5, src: null, camOn: false, camAlpha: 45 };

// OpenCV-like jet colour map, v in 0..1
function jet(v) {
  const c = (x) => Math.round(255 * Math.min(1, Math.max(0, x)));
  return `rgb(${c(1.5 - Math.abs(4 * v - 3))}, ${c(1.5 - Math.abs(4 * v - 2))}, ${c(1.5 - Math.abs(4 * v - 1))})`;
}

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
    const ox = (canvas.width - dw) / 2;
    const oy = (canvas.height - dh) / 2;
    ctx.drawImage(img, sx, sy, vw, vh, ox, oy, dw, dh);
    ctx.filter = 'none';
    if (data.cam && VIEW.camOn) {
      const g = data.cam.grid;
      const n = g.length;
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, dw, dh);
      ctx.clip();
      ctx.globalAlpha = VIEW.camAlpha / 100;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < g[i].length; j++) {
          const x0 = ((j * w) / g[i].length - sx) * s + ox;
          const x1 = (((j + 1) * w) / g[i].length - sx) * s + ox;
          const y0 = ((i * h) / n - sy) * s + oy;
          const y1 = (((i + 1) * h) / n - sy) * s + oy;
          ctx.fillStyle = jet(g[i][j]);
          ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        }
      }
      ctx.restore();
    }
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

  if (data.cam) {
    const wrap = document.createElement('label');
    wrap.className = 'roi-ctl roi-cam';
    const head = document.createElement('span');
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = VIEW.camOn;
    head.append(box, document.createTextNode(` ${data.cam.label || 'CAM'}`));
    const alpha = document.createElement('input');
    Object.assign(alpha, { type: 'range', min: 10, max: 90, step: 5, value: VIEW.camAlpha });
    alpha.disabled = !VIEW.camOn;
    box.addEventListener('change', () => {
      VIEW.camOn = box.checked;
      alpha.disabled = !box.checked;
      draw();
    });
    alpha.addEventListener('input', () => {
      VIEW.camAlpha = Number(alpha.value);
      draw();
    });
    // colour bar of the jet map: low on the left, high on the right
    const scale = document.createElement('span');
    scale.className = 'roi-cam-scale';
    const ramp = document.createElement('span');
    ramp.className = 'roi-cam-ramp';
    const stops = Array.from({ length: 9 }, (_, k) => `${jet(k / 8)} ${(k / 8) * 100}%`);
    ramp.style.background = `linear-gradient(to right, ${stops.join(', ')})`;
    scale.append(document.createTextNode('rendah'), ramp, document.createTextNode('tinggi'));
    wrap.append(head, alpha, scale);
    bar.appendChild(wrap);
  }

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
