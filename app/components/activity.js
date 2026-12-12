// Activity signals for the expert page (st.components.v2). Draws nothing.
// data = {url, token, hand_id, phase, joint}; hand_id null = no hand open (no signals).
// Posts 'heartbeat' every 15 s while the tab is visible, the window has focus and the expert moved the mouse,
// touched, scrolled or typed since the last tick; 'hidden' / 'shown' when the tab or window loses or gets focus.
// Listeners are installed once per page load; later calls only update what the signals refer to.
const TICK_MS = 15000;
const ST = { installed: false, ctx: null, lastInput: 0, lastTick: 0, hidden: false };

function post(kind) {
  const c = ST.ctx;
  if (!c || c.hand_id == null) return;
  const body = JSON.stringify({
    token: c.token,
    kind,
    hand_id: c.hand_id,
    phase: c.phase,
    joint: c.joint,
    client_ts: Date.now() / 1000,
  });
  fetch(c.url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body, keepalive: true }).catch(
    () => {},
  );
}

function setHidden(hidden) {
  if (hidden === ST.hidden) return;
  ST.hidden = hidden;
  post(hidden ? 'hidden' : 'shown');
}

function install() {
  const mark = () => {
    ST.lastInput = Date.now();
  };
  for (const ev of ['mousemove', 'mousedown', 'keydown', 'wheel', 'touchstart', 'scroll']) {
    window.addEventListener(ev, mark, { passive: true, capture: true });
  }
  document.addEventListener('visibilitychange', () => setHidden(document.visibilityState !== 'visible'));
  window.addEventListener('blur', () => setHidden(true));
  window.addEventListener('focus', () => setHidden(false));
  window.addEventListener('pagehide', () => setHidden(true));
  setInterval(() => {
    const now = Date.now();
    const active = ST.lastInput > ST.lastTick;
    ST.lastTick = now;
    if (active && document.visibilityState === 'visible' && document.hasFocus()) post('heartbeat');
  }, TICK_MS);
  ST.installed = true;
}

export default function (component) {
  ST.ctx = component.data;
  if (!ST.installed) install();
  return () => {
    if (ST.ctx === component.data) ST.ctx = null; // unmounted: no hand open any more
  };
}
