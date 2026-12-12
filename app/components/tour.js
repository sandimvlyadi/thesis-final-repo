// First-use guide for the expert page (st.components.v2). Draws nothing in its own slot: it puts an overlay on the
// page that dims everything but one element at a time and explains it in a small card.
// data = {run, steps: [{target, title, text}], buttons: {prev, next, done, skip}}
//   target: the key of an st.container(key=...), found through Streamlit's class "st-key-<key>".
//   run: a new value starts the guide again; the same value never restarts it on a rerun.
// Trigger 'ended' = {run, step, skipped} when the guide is closed.
const ST = { started: new Set(), root: null };

const CSS = `
.vtour-block { position: fixed; inset: 0; z-index: 999990; }
.vtour-spot { position: fixed; z-index: 999991; border-radius: 8px; pointer-events: none;
  box-shadow: 0 0 0 3px #ff6b6b, 0 0 0 9999px rgba(0, 0, 0, 0.62); transition: all 0.2s ease; }
.vtour-card { position: fixed; z-index: 999992; width: 340px; max-width: calc(100vw - 24px); box-sizing: border-box;
  padding: 14px 16px 12px; border-radius: 10px; background: #f8f9fa; color: #212529;
  font: 14px/1.5 system-ui, sans-serif; box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35); }
.vtour-card h4 { margin: 0 0 6px; font-size: 15px; }
.vtour-card p { margin: 0 0 12px; }
.vtour-row { display: flex; align-items: center; gap: 8px; }
.vtour-row .vtour-count { margin-right: auto; font-size: 12px; opacity: 0.6; }
.vtour-row button { font: 600 13px system-ui, sans-serif; padding: 5px 12px; border-radius: 6px; cursor: pointer;
  border: 1px solid #ced4da; background: #fff; color: #212529; }
.vtour-row button.primary { background: #ff4b4b; border-color: #ff4b4b; color: #fff; }
.vtour-row button.link { border: none; background: none; padding: 5px 4px; opacity: 0.7; }
`;

function ensureStyle() {
  if (document.getElementById('vtour-style')) return;
  const s = document.createElement('style');
  s.id = 'vtour-style';
  s.textContent = CSS;
  document.head.appendChild(s);
}

function close() {
  if (!ST.root) return;
  ST.root.cleanup();
  ST.root = null;
}

function start(data, send) {
  close();
  ensureStyle();
  const steps = data.steps.filter((s) => document.querySelector('.st-key-' + s.target));
  if (!steps.length) return;
  const block = document.createElement('div');
  block.className = 'vtour-block';
  const spot = document.createElement('div');
  spot.className = 'vtour-spot';
  const card = document.createElement('div');
  card.className = 'vtour-card';
  card.setAttribute('role', 'dialog');
  document.body.append(block, spot, card);
  let i = 0;

  const place = () => {
    const el = document.querySelector('.st-key-' + steps[i].target);
    if (!el) return;
    const r = el.getBoundingClientRect();
    const pad = 6;
    Object.assign(spot.style, {
      left: `${r.left - pad}px`,
      top: `${r.top - pad}px`,
      width: `${r.width + 2 * pad}px`,
      height: `${r.height + 2 * pad}px`,
    });
    const cw = card.offsetWidth;
    const ch = card.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let left;
    let top;
    if (r.right + pad + 16 + cw <= vw) {
      left = r.right + pad + 16; // right of the element
      top = r.top;
    } else if (r.width < vw / 2 && r.left - pad - 16 - cw >= 0) {
      left = r.left - pad - 16 - cw; // left of it
      top = r.top;
    } else {
      left = r.left; // below, or above when there is no room below
      top = r.bottom + pad + 12 + ch <= vh ? r.bottom + pad + 12 : r.top - pad - 12 - ch;
    }
    card.style.left = `${Math.min(Math.max(12, left), vw - cw - 12)}px`;
    card.style.top = `${Math.min(Math.max(12, top), vh - ch - 12)}px`;
  };

  const end = (skipped) => {
    close();
    send({ run: data.run, step: i + 1, skipped });
  };

  const show = () => {
    const s = steps[i];
    const b = data.buttons;
    const last = i === steps.length - 1;
    card.innerHTML = '';
    const h = document.createElement('h4');
    h.textContent = s.title;
    const p = document.createElement('p');
    p.textContent = s.text;
    const row = document.createElement('div');
    row.className = 'vtour-row';
    const count = document.createElement('span');
    count.className = 'vtour-count';
    count.textContent = `${i + 1} / ${steps.length}`;
    row.appendChild(count);
    const button = (text, cls, fn) => {
      const el = document.createElement('button');
      el.type = 'button';
      el.textContent = text;
      if (cls) el.className = cls;
      el.addEventListener('click', fn);
      row.appendChild(el);
      return el;
    };
    if (!last) button(b.skip, 'link', () => end(true));
    if (i > 0)
      button(b.prev, '', () => {
        i -= 1;
        show();
      });
    const next = button(last ? b.done : b.next, 'primary', () => {
      if (last) end(false);
      else {
        i += 1;
        show();
      }
    });
    card.append(h, p, row);
    const el = document.querySelector('.st-key-' + s.target);
    if (el) el.scrollIntoView({ block: 'center', behavior: 'instant' });
    requestAnimationFrame(place);
    next.focus({ preventScroll: true });
  };

  const onKey = (e) => {
    if (e.key === 'Escape') end(true);
  };
  window.addEventListener('resize', place);
  window.addEventListener('scroll', place, true);
  window.addEventListener('keydown', onKey);
  ST.root = {
    cleanup() {
      window.removeEventListener('resize', place);
      window.removeEventListener('scroll', place, true);
      window.removeEventListener('keydown', onKey);
      block.remove();
      spot.remove();
      card.remove();
    },
  };
  show();
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  if (data && data.run != null && !ST.started.has(data.run)) {
    ST.started.add(data.run);
    // let the page lay out its elements first
    setTimeout(() => start(data, (v) => setTriggerValue('ended', v)), 600);
  }
  return () => {
    // the page moved on (e.g. back to the list): never leave the overlay behind
    setTimeout(() => {
      if (!parentElement.isConnected) close();
    }, 0);
  };
}
