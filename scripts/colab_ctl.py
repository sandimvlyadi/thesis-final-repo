#!/usr/bin/env python3
"""Drive Google Colab from a local machine through the ``colab`` command-line client.

    uv run python scripts/colab_ctl.py up     [-s thesis] [--gpu L4]     # new VM (if none) + setup
    uv run python scripts/colab_ctl.py run    [-s thesis] --job NAME -- <thesis_final arguments ...>
    uv run python scripts/colab_ctl.py shell  [-s thesis] --job NAME -- '<bash command>'
    uv run python scripts/colab_ctl.py follow [-s thesis] --job NAME     # reattach to a job log
    uv run python scripts/colab_ctl.py stop   [-s thesis]                # release the VM (stops compute-unit usage)
    uv run python scripts/colab_ctl.py status [-s thesis]                # sessions, saved endpoint, unit usage
    uv run python scripts/colab_ctl.py keepalive [-s thesis] [--every 300] [--minutes 0]   # ping an idle VM

Requirements: the ``colab`` CLI (logged in), ``rclone`` with a remote that the VM can also use. Environment:
``RCLONE_CONF`` (local rclone config, default ``~/.config/rclone/rclone.conf``; uploaded to the VM),
``THESIS_FINAL_REMOTE`` (remote folder for runs, jobs and the data bundle, default ``gdrive:thesis-final-repo``),
``COLAB_BIN`` (default ``colab``) and ``COLAB_CTL_STATE`` (default ``~/.config/thesis-final/colab_ctl.json``).

Setup (``up``): the repository code (src, configs, scripts, tests, pyproject, uv.lock) is uploaded as a tarball
to ``/content/thesis-final-repo``; the local rclone config is uploaded to ``profile.sync.rclone_config``;
``uv sync --frozen --no-dev`` installs the exact versions of ``uv.lock`` (torch cu130); the data bundle is
downloaded from ``profile.setup.data_bundle``, its SHA-256 is checked against ``profile.setup.data_bundle_sha256``,
and it is extracted to ``profile.setup.extract_to``.

Jobs run detached on the VM through a Python runner (log ``/content/jobs/<name>.log``), so a dropped websocket
does not stop training. The runner:

* runs the job in its own process group, with a watchdog ``--max-hours`` (default 8; the job is stopped with
  exit code 124);
* copies the log to the remote every 2 minutes and the exit code at the end: ``<remote>/jobs/<session>/<job>/``.

``follow`` prints the log from the last position. If the ``colab`` CLI loses the session ("Connection was lost",
"Session '...' not found"), the VM may keep running and using compute units; ``follow`` then switches to
watching the log and exit code on the remote, and ``--stop-after`` still releases the VM by its endpoint name.
The endpoint is saved by ``up``; ``stop`` also releases it if it is still listed (``[?]`` in ``colab sessions``).
Run folders are synced by the package itself (``profile=colab``: required, after every seed and OOF fold).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB = os.environ.get('COLAB_BIN', 'colab')
RCLONE_CONF = Path(os.environ.get('RCLONE_CONF', '~/.config/rclone/rclone.conf')).expanduser()
REMOTE_REPO = '/content/thesis-final-repo'
JOBS = '/content/jobs'
CODE_ITEMS = ('src', 'configs', 'scripts', 'tests', 'pyproject.toml', 'uv.lock', 'README.md', 'LICENSE')
POLL = 60  # seconds per follow call
DRIVE_POLL = 60  # seconds between remote checks once the CLI session is lost
SYNC_EVERY = 120  # seconds between log copies to the remote (on the VM)
STATE = Path(os.environ.get('COLAB_CTL_STATE', '~/.config/thesis-final/colab_ctl.json')).expanduser()
# `colab sessions` lines: "[<name>] <endpoint> | Hardware: ...";
# an orphaned VM without a local record: "[?] <endpoint> | ..."
SESSION_RE = re.compile(r'^\[(?P<name>[^\]]+)\]\s+(?P<ep>\S+)\s+\|', re.M)
KEEPALIVE = 300  # seconds without an exec before a keep-alive ping is sent
_EXEC_LOCK = threading.Lock()  # one exec on the kernel at a time (poller or ping)
_LAST_EXEC = [time.time()]
LOST_RE = re.compile(r"Session '[^']*' (?:not found|appears to be lost)|Connection was lost|No active sessions")


def log(msg: str) -> None:
    print(f'[colab_ctl {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def colab(*args: str, timeout: float = 300, check: bool = True, quiet: bool = False) -> tuple[int, str]:
    """Run one colab CLI command with a timeout; its output is echoed."""
    cmd = [COLAB, *args]
    if not quiet:
        log('$ ' + ' '.join(shlex.quote(a) for a in cmd))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        out, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b'').decode() if isinstance(exc.stdout, bytes) else (exc.stdout or '')
        rc = 124
    if out and not quiet:
        sys.stdout.write(out if out.endswith('\n') else out + '\n')
    if check and rc != 0:
        raise SystemExit(f'colab command failed ({rc}): {" ".join(cmd)}')
    return rc, out


def exec_py(session: str, code: str, timeout: int, check: bool = True, quiet: bool = False) -> tuple[int, str]:
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(code)
    try:
        with _EXEC_LOCK:
            try:
                return colab(
                    'exec',
                    '-s',
                    session,
                    '--timeout',
                    str(timeout),
                    '-f',
                    f.name,
                    timeout=timeout + 60,
                    check=check,
                    quiet=quiet,
                )
            finally:
                _LAST_EXEC[0] = time.time()
    finally:
        os.unlink(f.name)


def ping(session: str) -> bool:
    """A tiny execution on the kernel so the session is not considered idle (activity-based liveness)."""
    if not _EXEC_LOCK.acquire(blocking=False):  # the poller is executing: that is activity already
        return True
    try:
        rc, out = colab(
            'exec', '-s', session, '--timeout', '30', '-f', _ping_file(), timeout=120, check=False, quiet=True
        )
        _LAST_EXEC[0] = time.time()
        return rc == 0 and not LOST_RE.search(out)
    finally:
        _EXEC_LOCK.release()


def _ping_file() -> str:
    path = Path(tempfile.gettempdir()) / 'colab_ctl_ping.py'
    if not path.is_file():
        path.write_text('pass\n')
    return str(path)


class KeepAlive(threading.Thread):
    """Background thread: ping when there was no exec for ``every`` seconds; ends on ``stop()``."""

    def __init__(self, session: str, every: int = KEEPALIVE):
        super().__init__(daemon=True)
        self.session, self.every, self._stop_evt = session, every, threading.Event()
        self.pings = self.failures = 0

    def run(self) -> None:
        while not self._stop_evt.wait(min(30, self.every)):
            if time.time() - _LAST_EXEC[0] < self.every:
                continue
            if ping(self.session):
                self.pings += 1
            else:
                self.failures += 1
                log(f'keep-alive: ping to session {self.session} failed ({self.failures}x)')

    def stop(self) -> None:
        self._stop_evt.set()


def list_sessions() -> list[tuple[str, str]]:
    """``[(name, endpoint)]`` from ``colab sessions``; name ``?`` = orphaned VM (no local CLI record)."""
    _, out = colab('sessions', check=False, quiet=True)
    return parse_sessions(out)


def parse_sessions(out: str) -> list[tuple[str, str]]:
    return [(m['name'], m['ep']) for m in SESSION_RE.finditer(out)]


def session_active(session: str) -> bool:
    return any(name == session for name, _ in list_sessions())


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def save_endpoint(session: str, endpoint: str | None) -> None:
    state = load_state()
    if endpoint is None:
        state.pop(session, None)
    else:
        state[session] = {'endpoint': endpoint, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2))


def saved_endpoint(session: str) -> str | None:
    return load_state().get(session, {}).get('endpoint')


def endpoint_listed(endpoint: str) -> bool:
    return any(ep == endpoint for _, ep in list_sessions())


def usage_line() -> str:
    _, out = colab('usage', check=False, quiet=True)
    return ' | '.join(line.strip() for line in out.splitlines() if line.strip())


def profile_setup() -> dict:
    """Settings of the colab profile, resolved locally (``THESIS_FINAL_REMOTE`` is forwarded to the VM)."""
    sys.path.insert(0, str(ROOT / 'src'))
    from thesis_final.config import compose

    p = compose(['profile=colab']).profile
    return {
        'bundle': p.setup.data_bundle,
        'sha256': p.setup.data_bundle_sha256,
        'extract_to': p.setup.extract_to,
        'data_root': p.data_root,
        'rclone_config': p.sync.rclone_config,
        'runs_remote': p.sync.remote,
    }


def jobs_remote(session: str, job: str) -> str:
    """``<remote>/jobs/<session>/<job>`` (next to ``<remote>/runs`` of the colab profile)."""
    runs = profile_setup()['runs_remote']
    return f'{runs.rsplit("/", 1)[0]}/jobs/{session}/{job}'


def env_prefix() -> str:
    """Shell prefix that forwards ``THESIS_FINAL_REMOTE`` to commands on the VM."""
    remote = os.environ.get('THESIS_FINAL_REMOTE')
    return f'export THESIS_FINAL_REMOTE={shlex.quote(remote)}; ' if remote else ''


# ------------------------------------------------------------------ detached jobs

RUNNER = r'''
"""Job runner on the VM (written by colab_ctl.py): own process group, watchdog, log and exit code to the remote."""
import json, os, signal, subprocess, sys, time
P = json.load(open(sys.argv[1]))


def sync(src, name):
    if not P['remote'] or not os.path.exists(P['rclone_config']) or not os.path.exists(src):
        return
    try:
        subprocess.run(['rclone', '--config', P['rclone_config'], 'copyto', src, P['remote'] + '/' + name, '-q'],
                       timeout=120, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:                       # rclone not installed yet (setup job), timeout, ...
        pass


child = subprocess.Popen(['bash', '-c', P['cmd']], cwd=P['cwd'], start_new_session=True)
deadline = time.time() + P['max_seconds'] if P['max_seconds'] else None
last = time.time()
code = None
while child.poll() is None:
    time.sleep(2)
    if time.time() - last >= P['sync_every']:
        sys.stdout.flush()
        sync(P['log'], 'job.log')
        last = time.time()
    if deadline is not None and time.time() > deadline:
        print('[colab_ctl] watchdog: job exceeded %g hours, stopped' % (P['max_seconds'] / 3600), flush=True)
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        code = 124
        break
if code is None:
    code = child.returncode if child.returncode >= 0 else 128 - child.returncode
print('[colab_ctl] job finished, exit code %d' % code, flush=True)
sync(P['log'], 'job.log')
tmp = P['rc'] + '.tmp'
with open(tmp, 'w') as f:
    f.write(str(code))
sync(tmp, 'job.rc')
os.replace(tmp, P['rc'])                    # last: local follow only sees "done" once the remote has the files
'''


def _poller(job: str, params: dict | None, window: int) -> str:
    """Python script for the VM: start the job runner (with ``params``, if not started yet), then stream the log
    for ``window`` seconds."""
    return f"""
import json, os, pathlib, subprocess, sys, time
d = pathlib.Path({JOBS!r}); d.mkdir(exist_ok=True)
log_f, pid_f, rc_f, off_f = (d / {job!r}).with_suffix('.log'), d / '{job}.pid', d / '{job}.rc', d / '{job}.offset'
params = {params!r}
def running():
    if rc_f.exists():                       # written by the runner right before it exits
        return False
    try:
        pid = int(pid_f.read_text())
        try:                                # child of this kernel: reap the zombie
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return False
        except ChildProcessError:
            pass
        os.kill(pid, 0)
        return True
    except Exception:
        return False
if params is not None and not pid_f.exists():
    runner, pfile = d / '{job}.runner.py', d / '{job}.params.json'
    runner.write_text({RUNNER!r})
    cwd = {REMOTE_REPO!r} if pathlib.Path({REMOTE_REPO!r}).is_dir() else '/content'
    params.update(log=str(log_f), rc=str(rc_f), cwd=cwd)
    pfile.write_text(json.dumps(params))
    lf = open(log_f, 'w', buffering=1)
    p = subprocess.Popen([sys.executable, '-u', str(runner), str(pfile)], stdout=lf, stderr=subprocess.STDOUT,
                         start_new_session=True)
    pid_f.write_text(str(p.pid)); off_f.write_text('0')
    print('[vm] job {job} started, PID', p.pid, flush=True)
elif not pid_f.exists():
    print('__JOB_MISSING__', flush=True); sys.exit(0)
off = int(off_f.read_text()) if off_f.exists() else 0
def drain():
    global off
    if log_f.exists():
        with open(log_f, errors='replace') as f:
            f.seek(off); chunk = f.read()
            if chunk:
                sys.stdout.write(chunk); sys.stdout.flush(); off = f.tell(); off_f.write_text(str(off))
for _ in range({window}):
    drain()
    if not running():
        time.sleep(1); drain()
        code = rc_f.read_text().strip() if rc_f.exists() else '99'    # 99 = process died without an exit code
        print('__JOB_DONE_RC_' + code + '__', flush=True); break
    time.sleep(1)
"""


def job_params(session: str, job: str, cmd: str, max_hours: float | None) -> dict:
    setup = profile_setup()
    return {
        'cmd': cmd,
        'max_seconds': int(max_hours * 3600) if max_hours else 0,
        'sync_every': SYNC_EVERY,
        'remote': jobs_remote(session, job),
        'rclone_config': setup['rclone_config'],
    }


def rclone_cat(path: str) -> str | None:
    r = subprocess.run(
        ['rclone', '--config', str(RCLONE_CONF), 'cat', path], capture_output=True, text=True, timeout=180, check=False
    )
    return r.stdout if r.returncode == 0 else None


def follow_drive(session: str, job: str, endpoint: str | None) -> int:
    """Watch a job through the log/exit-code copies on the remote (CLI session lost, the VM may still be alive)."""
    remote = jobs_remote(session, job)
    log(f'watching job {job} on the remote: {remote}/job.{{log,rc}} (every {DRIVE_POLL} s)')
    seen = 0
    while True:
        text = rclone_cat(f'{remote}/job.log')
        if text is not None and len(text) > seen:
            new = text[seen:] if seen else '\n'.join(text.splitlines()[-20:]) + '\n'
            sys.stdout.write(new)
            sys.stdout.flush()
            seen = len(text)
        rc = rclone_cat(f'{remote}/job.rc')
        if rc is not None and rc.strip():
            code = int(rc.strip())
            log(f'job {job} finished (remote), exit code {code}')
            return code
        if endpoint is not None and not endpoint_listed(endpoint):
            log(f'VM {endpoint} is no longer listed and the job has not written an exit code to the remote')
            return 99
        time.sleep(DRIVE_POLL)


def follow(session: str, job: str, params: dict | None = None) -> int:
    ka = KeepAlive(session)
    ka.start()
    try:
        return _follow(session, job, params, ka)
    finally:
        ka.stop()


def _follow(session: str, job: str, params: dict | None, ka: KeepAlive | None = None) -> int:
    first = True
    while True:
        rc, out = exec_py(session, _poller(job, params if first else None, POLL), POLL + 30, check=False, quiet=True)
        # Keep sending the job parameters until one call has run on the VM: a first call that fails (e.g. a hung
        # `colab exec`) must not turn into "job does not exist". Safe to repeat: the VM starts the runner only
        # while its PID file is missing.
        if rc == 0 or '[vm] job' in out or '__JOB_DONE_RC_' in out:
            first = False
        if '__JOB_DONE_RC_' in out:
            sys.stdout.write(out)
            code = int(out.split('__JOB_DONE_RC_')[1].split('__')[0] or 1)
            log(f'job {job} finished, exit code {code}')
            return code
        if '__JOB_MISSING__' in out:
            raise SystemExit(f'job {job} does not exist on the VM')
        if LOST_RE.search(out) and not session_active(session):
            ep = saved_endpoint(session)
            state = 'is still listed' if ep and endpoint_listed(ep) else 'is not visible'
            log(
                f'CLI session {session} lost; VM {ep or "?"} {state} in `colab sessions` and may still be '
                f'using compute units'
            )
            if ka is not None:
                ka.stop()  # the CLI no longer knows the session: no pings possible
            return follow_drive(session, job, ep)
        if not LOST_RE.search(out):  # keep log chunks already fetched from the VM
            sys.stdout.write(out)
            sys.stdout.flush()
        if rc != 0:
            time.sleep(5)


# ------------------------------------------------------------------ commands


def cmd_up(a) -> int:
    old = saved_endpoint(a.session)
    if not session_active(a.session):
        if old and endpoint_listed(old):
            log(
                f'WARNING: old VM {old} (session {a.session}) is still listed without a CLI record and uses units; '
                f'release it with: colab stop -s {old}'
            )
        colab('new', '-s', a.session, '--gpu', a.gpu, timeout=600)
    ep = next((e for name, e in list_sessions() if name == a.session), None)
    save_endpoint(a.session, ep)
    log(f'session {a.session}: endpoint {ep} (saved in {STATE})')
    setup = profile_setup()
    tar_path = Path(tempfile.gettempdir()) / 'thesis_final_code.tar.gz'
    with tarfile.open(tar_path, 'w:gz') as tar:
        for item in CODE_ITEMS:
            tar.add(
                ROOT / item,
                arcname=item,
                filter=lambda t: None if '__pycache__' in t.name or t.name.endswith('.pyc') else t,
            )
    colab('upload', '-s', a.session, str(tar_path), '/content/thesis_final_code.tar.gz', timeout=300)
    if not RCLONE_CONF.is_file():
        raise SystemExit(f'rclone config does not exist: {RCLONE_CONF} (set RCLONE_CONF)')
    colab('upload', '-s', a.session, str(RCLONE_CONF), setup['rclone_config'], timeout=120)

    bundle_name = setup['bundle'].rsplit('/', 1)[-1]
    script = f'''set -euo pipefail
{env_prefix()}
rm -rf {REMOTE_REPO} && mkdir -p {REMOTE_REPO} && tar -xzf /content/thesis_final_code.tar.gz -C {REMOTE_REPO}
command -v rclone >/dev/null || (apt-get update -qq && apt-get install -y -qq rclone)
command -v uv >/dev/null || pip install -q uv
cd {REMOTE_REPO} && uv sync --frozen --no-dev
if [ ! -f {setup['data_root']}/train/_annotation_be_scores.json ]; then
  rclone --config {setup['rclone_config']} copy {setup['bundle']} /content/
  echo "{setup['sha256']}  /content/{bundle_name}" | sha256sum -c -
  mkdir -p {setup['extract_to']} && tar -xzf /content/{bundle_name} -C {setup['extract_to']}
fi
.venv/bin/python -m thesis_final check --stage 4 profile=colab --splits train,val,test
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc
'''
    job = f'setup_{int(time.time())}'
    return follow(a.session, job, job_params(a.session, job, script, max_hours=1))


def cmd_run(a) -> int:
    cmd = f'{env_prefix()}cd {REMOTE_REPO} && .venv/bin/python -u -m thesis_final ' + ' '.join(
        shlex.quote(x) for x in a.args
    )
    return _start(a, cmd)


def cmd_shell(a) -> int:
    return _start(a, f'{env_prefix()}cd {REMOTE_REPO} && ' + ' '.join(a.args))


def _start(a, cmd: str) -> int:
    log(f'job {a.job}: {cmd} (watchdog {a.max_hours:g} h)' if a.max_hours else f'job {a.job}: {cmd}')
    try:
        code = follow(a.session, a.job, job_params(a.session, a.job, cmd, a.max_hours))
    finally:
        if a.stop_after:
            stop(a.session)
    return code


def stop(session: str) -> int:
    """Release the named session, then the saved endpoint if it is still listed (orphaned VM after a lost session)."""
    colab('stop', '-s', session, check=False)
    ep = saved_endpoint(session)
    if ep and endpoint_listed(ep):
        log(f'endpoint {ep} is still listed; releasing it')
        colab('stop', '-s', ep, check=False)
    if ep and endpoint_listed(ep):
        log(f'FAILED to release {ep}; check `colab sessions` and release it manually')
        return 1
    save_endpoint(session, None)
    log(usage_line())
    return 0


def cmd_follow(a) -> int:
    try:
        return follow(a.session, a.job)
    finally:
        if a.stop_after:
            stop(a.session)


def cmd_keepalive(a) -> int:
    """Ping an idle session every ``--every`` seconds until Ctrl-C, ``--minutes`` elapse, or the session is lost."""
    end = time.time() + a.minutes * 60 if a.minutes else None
    log(f'keep-alive session {a.session}: ping every {a.every} s' + (f' for {a.minutes:g} min' if end else ' (Ctrl-C)'))
    n = 0
    try:
        while end is None or time.time() < end:
            if not ping(a.session):
                log(f'ping failed; session {a.session} may be lost: check `status`')
                return 1
            n += 1
            log(f'ping {n} ok')
            time.sleep(a.every if end is None else max(0, min(a.every, end - time.time())))
    except KeyboardInterrupt:
        pass
    return 0


def cmd_stop(a) -> int:
    return stop(a.session)


def cmd_status(a) -> int:
    ep = saved_endpoint(a.session)
    sessions = list_sessions()
    for name, e in sessions:
        mark = ' <- saved endpoint' if e == ep else ''
        print(f'[{name}] {e}{mark}')
    if not sessions:
        print('no active Colab sessions')
    if ep and not any(e == ep for _, e in sessions):
        print(f'saved endpoint {ep} is no longer listed')
    print(usage_line())
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('up', 'run', 'shell', 'follow', 'stop', 'status', 'keepalive'):
        p = sub.add_parser(name)
        p.add_argument('-s', '--session', default='thesis')
        if name == 'up':
            p.add_argument('--gpu', default='L4')
        if name in ('run', 'shell', 'follow'):
            p.add_argument('--job', required=True, help='job name (letters, digits, -, _)')
        if name in ('run', 'shell', 'follow'):
            p.add_argument(
                '--stop-after', action='store_true', help='release the VM when the job ends (also on failure)'
            )
        if name == 'keepalive':
            p.add_argument('--every', type=int, default=KEEPALIVE, help='seconds between pings')
            p.add_argument('--minutes', type=float, default=0, help='stop after N minutes; 0 = until Ctrl-C')
        if name in ('run', 'shell'):
            p.add_argument(
                '--max-hours',
                type=float,
                default=8.0,
                help='watchdog: stop the job after N hours (exit code 124); 0 = no limit',
            )
            p.add_argument('args', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if getattr(a, 'args', None) and a.args[0] == '--':
        a.args = a.args[1:]
    return {
        'up': cmd_up,
        'run': cmd_run,
        'shell': cmd_shell,
        'follow': cmd_follow,
        'stop': cmd_stop,
        'status': cmd_status,
        'keepalive': cmd_keepalive,
    }[a.command](a)


if __name__ == '__main__':
    sys.exit(main())
