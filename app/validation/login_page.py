"""The login page served by ``app/server.py`` at ``/masuk``: plain HTML outside Streamlit, so the password goes
straight to the server in a form post and never through a Streamlit session."""

from __future__ import annotations

from html import escape

INFO = frozenset({'out'})  # shown plainly; the others are warnings
MESSAGES = {
    'bad': 'Username atau password salah.',
    'locked': 'Terlalu banyak percobaan yang gagal. Akun ini dikunci 15 menit.',
    'out': 'Anda sudah keluar.',
    'expired': 'Sesi Anda berakhir. Silakan masuk lagi.',
}

_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Masuk · Validasi skor erosi SvdH</title>
<style>
  :root { color-scheme: light dark; --bg: #ffffff; --fg: #31333f; --muted: #6b6f7b; --line: #d5d7de;
    --field: #f0f2f6; --accent: #ff4b4b; --warn-bg: #fff3f3; --warn-fg: #b4232c; }
  @media (prefers-color-scheme: dark) { :root { --bg: #0e1117; --fg: #fafafa; --muted: #a3a8b8; --line: #3a3d48;
    --field: #262730; --warn-bg: #3b1d20; --warn-fg: #ff9a9f; } }
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: var(--bg); color: var(--fg); font: 15px/1.5 "Source Sans 3", "Source Sans Pro", system-ui, sans-serif; }
  main { width: 100%; max-width: 380px; padding: 24px; }
  h1 { font-size: 1.5rem; margin: 0 0 4px; }
  .sub { color: var(--muted); margin: 0 0 24px; }
  label { display: block; font-size: 0.875rem; margin: 14px 0 4px; }
  input { width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--line); background: var(--field);
    color: var(--fg); font: inherit; }
  input:focus { outline: 2px solid var(--accent); outline-offset: 0; border-color: transparent; }
  button { margin-top: 22px; width: 100%; padding: 10px; border: none; border-radius: 8px; background: var(--accent);
    color: #fff; font-family: inherit; font-size: 1rem; font-weight: 600; cursor: pointer; }
  .msg { padding: 10px 12px; border-radius: 8px; background: var(--warn-bg); color: var(--warn-fg);
    margin-bottom: 8px; }
  .msg.info { background: var(--field); color: var(--fg); }
  footer { margin-top: 32px; font-size: 0.78rem; color: var(--muted); }
  footer a { color: inherit; }
</style>
</head>
<body>
<main>
  <h1>Validasi skor erosi SvdH</h1>
  <p class="sub">Masuk dengan akun yang diberikan peneliti.</p>
  {message}
  <form method="post" action="/masuk" autocomplete="on">
    <label for="u">Username</label>
    <input id="u" name="username" autocomplete="username" required autofocus value="{username}">
    <label for="p">Password</label>
    <input id="p" name="password" type="password" autocomplete="current-password" required>
    <button type="submit">Masuk</button>
  </form>
  <footer>
    Alat riset, bukan alat diagnosis klinis.<br>
    Citra: RAM-H1200 v1 (CC BY-NC-SA 4.0), hanya untuk riset non-komersial.
    <a href="https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1">Sumber dataset</a>.
  </footer>
</main>
</body>
</html>
"""


def render(message: str | None = None, username: str = '') -> str:
    text = MESSAGES.get(message or '')
    cls = 'msg info' if message in INFO else 'msg'
    box = f'<div class="{cls}" role="alert">{escape(text)}</div>' if text else ''
    return _PAGE.replace('{message}', box).replace('{username}', escape(username, quote=True))
