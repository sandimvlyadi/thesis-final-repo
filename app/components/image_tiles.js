// Grid of images whose notes appear as a tooltip on hover or keyboard focus (st.components.v2).
// data = {cols, tiles: [{src, alt, lines: [text]}]}
export default function (component) {
  const { data, parentElement } = component;
  parentElement.querySelectorAll('.tiles-root').forEach((n) => n.remove());
  const root = document.createElement('div');
  root.className = 'tiles-root';
  root.style.gridTemplateColumns = `repeat(${data.cols || 4}, minmax(0, 1fr))`;
  for (const t of data.tiles) {
    const fig = document.createElement('figure');
    fig.className = 'tile';
    fig.tabIndex = 0;
    fig.setAttribute('aria-label', [t.alt, ...t.lines].join('. '));
    const img = document.createElement('img');
    img.src = t.src;
    img.alt = t.alt || '';
    const tip = document.createElement('figcaption');
    tip.className = 'tile-tip';
    for (const line of t.lines) {
      const div = document.createElement('div');
      div.textContent = line;
      tip.appendChild(div);
    }
    fig.appendChild(img);
    fig.appendChild(tip);
    root.appendChild(fig);
  }
  parentElement.appendChild(root);
  return () => root.remove();
}
