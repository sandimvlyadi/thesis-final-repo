// A small table of numbers whose cells can be clicked (st.components.v2).
// data = {caption, corner, cols: [label], rows: [{label, cells: [{t, c, tip, r, k}]}], pickable}
// c: space-separated classes (sel, used, pad, zero, max, diff, muted); r/k: the cell's own coordinates,
// sent back on click as the trigger value 'picked' = {r, k}.
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  parentElement.querySelectorAll('.vg-root').forEach((n) => n.remove());
  const root = document.createElement('div');
  root.className = 'vg-root';
  parentElement.appendChild(root);

  const table = document.createElement('table');
  table.className = data.compact ? 'vg compact' : 'vg';
  if (data.caption) {
    const cap = document.createElement('caption');
    cap.textContent = data.caption;
    table.appendChild(cap);
  }
  const head = document.createElement('tr');
  const corner = document.createElement('th');
  corner.textContent = data.corner || '';
  corner.className = 'corner';
  head.appendChild(corner);
  for (const c of data.cols) {
    const th = document.createElement('th');
    th.textContent = c;
    head.appendChild(th);
  }
  table.appendChild(head);
  for (const row of data.rows) {
    const tr = document.createElement('tr');
    const th = document.createElement('th');
    th.textContent = row.label;
    tr.appendChild(th);
    for (const cell of row.cells) {
      const td = document.createElement('td');
      td.textContent = cell.t;
      if (cell.c) td.className = cell.c;
      if (cell.tip) td.title = cell.tip;
      if (data.pickable && cell.r !== undefined) {
        td.classList.add('pick');
        td.tabIndex = 0;
        const pick = () => setTriggerValue('picked', { r: cell.r, k: cell.k });
        td.addEventListener('click', pick);
        td.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            pick();
          }
        });
      }
      tr.appendChild(td);
    }
    table.appendChild(tr);
  }
  root.appendChild(table);
  return () => root.remove();
}
