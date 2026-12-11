// Full hand radiograph with clickable joint boxes (st.components.v2).
// data = {src, width, height, boxes: [{joint, x, y, w, h, tone, text}], selected, maxHeight}
// tone: 'neutral' | 'blue' | 'yellow'; the selected box is drawn on top with a thicker outline.
// Clicking a box sends the trigger value 'clicked' = joint name.
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  // The function runs again whenever the data changes: drop what an earlier run drew.
  parentElement.querySelectorAll('.hand-root').forEach((n) => n.remove());
  const root = document.createElement('div');
  root.className = 'hand-root';
  parentElement.appendChild(root);

  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${data.width} ${data.height}`);
  svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
  svg.style.maxHeight = `${data.maxHeight || 720}px`;
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Radiograf tangan dengan kotak sendi');

  const img = document.createElementNS(NS, 'image');
  img.setAttribute('href', data.src);
  img.setAttribute('width', data.width);
  img.setAttribute('height', data.height);
  svg.appendChild(img);

  const stroke = Math.max(2, data.width / 260);
  const font = Math.max(14, data.width / 38);
  const boxes = [...data.boxes].sort((a, b) => (a.joint === data.selected) - (b.joint === data.selected));
  for (const b of boxes) {
    const g = document.createElementNS(NS, 'g');
    g.classList.add('box', `tone-${b.tone || 'neutral'}`);
    if (b.joint === data.selected) g.classList.add('selected');
    g.setAttribute('tabindex', '0');
    g.setAttribute('role', 'button');
    g.setAttribute('aria-label', `Sendi ${b.joint}`);

    const r = document.createElementNS(NS, 'rect');
    r.setAttribute('x', b.x);
    r.setAttribute('y', b.y);
    r.setAttribute('width', b.w);
    r.setAttribute('height', b.h);
    r.setAttribute('stroke-width', b.joint === data.selected ? stroke * 2.2 : stroke);
    g.appendChild(r);

    const t = document.createElementNS(NS, 'text');
    t.setAttribute('x', b.x + stroke * 2);
    t.setAttribute('y', b.y + font + stroke);
    t.setAttribute('font-size', font);
    t.textContent = b.text ? `${b.joint} · ${b.text}` : b.joint;
    g.appendChild(t);

    const title = document.createElementNS(NS, 'title');
    title.textContent = b.text ? `${b.joint}: ${b.text}` : b.joint;
    g.appendChild(title);

    const pick = () => setTriggerValue('clicked', b.joint);
    g.addEventListener('click', pick);
    g.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        pick();
      }
    });
    svg.appendChild(g);
  }
  root.appendChild(svg);
  return () => root.remove();
}
