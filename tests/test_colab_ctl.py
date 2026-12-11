"""Tests of ``scripts/colab_ctl.py`` without Colab: the job runner (watchdog, exit code, copies to the remote with a
fake rclone), the poller, watching through the remote when the CLI session is lost, and releasing an orphaned VM
through the saved endpoint."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ctl(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('colab_ctl', ROOT / 'scripts' / 'colab_ctl.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, 'STATE', tmp_path / 'state.json')
    monkeypatch.setattr(mod, 'log', lambda msg: print(f'[log] {msg}'))
    return mod


@pytest.fixture
def fake_rclone(tmp_path, monkeypatch):
    """``rclone --config C copyto SRC gdrive:a/b`` -> copy to ``<tmp>/drive/a/b``."""
    bin_dir, drive = tmp_path / 'bin', tmp_path / 'drive'
    bin_dir.mkdir()
    script = bin_dir / 'rclone'
    script.write_text(f"""#!{sys.executable}
import shutil, sys, pathlib
args = sys.argv[1:]
i = args.index('copyto')
dst = pathlib.Path({str(drive)!r}) / args[i + 2].split(':', 1)[1]
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(args[i + 1], dst)
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')
    conf = tmp_path / 'colab.conf'
    conf.write_text('')
    return drive, conf


def _run_runner(ctl, tmp_path, cmd: str, max_seconds: int, conf: Path) -> tuple[int, str, float]:
    runner = tmp_path / 'runner.py'
    runner.write_text(ctl.RUNNER)
    log, rc = tmp_path / 'job.log', tmp_path / 'job.rc'
    params = {
        'cmd': cmd,
        'max_seconds': max_seconds,
        'sync_every': 1,
        'remote': 'gdrive:repo/jobs/s/j',
        'rclone_config': str(conf),
        'log': str(log),
        'rc': str(rc),
        'cwd': str(tmp_path),
    }
    (tmp_path / 'p.json').write_text(json.dumps(params))
    t0 = time.time()
    with open(log, 'w') as f:
        subprocess.run(
            [sys.executable, '-u', str(runner), str(tmp_path / 'p.json')],
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=True,
        )
    return int(rc.read_text()), log.read_text(), time.time() - t0


def test_parse_sessions_and_lost_patterns(ctl):
    out = (
        '[thesis] gpu-l4-s-abc | Hardware: L4 | Shape: Standard\n'
        '[?] gpu-l4-s-ass1a0-yo6oohfs4t6x | Hardware: L4 | Shape: Standard | Variant: GPU\n'
    )
    assert ctl.parse_sessions(out) == [('thesis', 'gpu-l4-s-abc'), ('?', 'gpu-l4-s-ass1a0-yo6oohfs4t6x')]
    for msg in (
        'RuntimeError: Connection was lost.',
        "[colab] Session 'thesis' not found.",
        "[colab] Session 'thesis' appears to be lost (404/401). Cleaning up.",
    ):
        assert ctl.LOST_RE.search(msg), msg
    assert not ctl.LOST_RE.search('s42 ep 03/49 loss=0.3')


def test_runner_exit_code_and_drive_copy(ctl, tmp_path, fake_rclone):
    drive, conf = fake_rclone
    code, text, _ = _run_runner(ctl, tmp_path, 'echo hello; sleep 2; exit 3', 0, conf)
    assert code == 3 and 'hello' in text and 'exit code 3' in text
    assert (drive / 'repo/jobs/s/j/job.rc').read_text() == '3'
    assert 'hello' in (drive / 'repo/jobs/s/j/job.log').read_text()


def test_runner_watchdog_kills_process_group(ctl, tmp_path, fake_rclone):
    _, conf = fake_rclone
    marker = tmp_path / 'must-not-exist'
    code, text, dt = _run_runner(ctl, tmp_path, f'(sleep 30; touch {marker}) & sleep 30; touch {marker}', 2, conf)
    assert code == 124 and 'watchdog' in text and dt < 30
    time.sleep(1)
    assert not marker.exists()  # grandchild processes are stopped too


def test_runner_without_rclone_still_finishes(ctl, tmp_path):
    code, _, _ = _run_runner(ctl, tmp_path, 'true', 0, tmp_path / 'missing.conf')
    assert code == 0


def test_poller_starts_runner_and_reports_done(ctl, tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, 'JOBS', str(tmp_path / 'jobs'))
    monkeypatch.setattr(ctl, 'REMOTE_REPO', str(tmp_path))
    params = {
        'cmd': 'echo from-job; exit 5',
        'max_seconds': 0,
        'sync_every': 120,
        'remote': '',
        'rclone_config': '/does/not/exist',
    }
    out = subprocess.run(
        [sys.executable, '-c', ctl._poller('j1', params, 30)], capture_output=True, text=True, timeout=60
    ).stdout
    assert 'job j1 started' in out and 'from-job' in out and '__JOB_DONE_RC_5__' in out
    again = subprocess.run(
        [sys.executable, '-c', ctl._poller('j1', None, 5)], capture_output=True, text=True, timeout=60
    ).stdout  # reattach: the job is not started again
    assert '__JOB_DONE_RC_5__' in again and 'started' not in again


def test_follow_switches_to_drive_when_session_lost(ctl, monkeypatch):
    monkeypatch.setattr(ctl, 'exec_py', lambda *a, **k: (1, 'RuntimeError: Connection was lost.\n'))
    monkeypatch.setattr(ctl, 'list_sessions', lambda: [('?', 'gpu-ep')])
    ctl.save_endpoint('thesis', 'gpu-ep')
    called = {}
    monkeypatch.setattr(ctl, 'follow_drive', lambda s, j, ep: called.update(s=s, j=j, ep=ep) or 7)
    assert ctl.follow('thesis', 'job1') == 7
    assert called == {'s': 'thesis', 'j': 'job1', 'ep': 'gpu-ep'}


def test_follow_drive_until_rc_or_vm_gone(ctl, monkeypatch, capsys):
    monkeypatch.setattr(ctl, 'DRIVE_POLL', 0)
    monkeypatch.setattr(ctl, 'jobs_remote', lambda s, j: 'gdrive:r/jobs/s/j')
    files = iter([('line1\n', None), ('line1\nline2\n', None), ('line1\nline2\ndone\n', '0')])
    state = {}

    def cat(path):
        if path.endswith('job.log'):
            state['cur'] = next(files)
            return state['cur'][0]
        return state['cur'][1]

    monkeypatch.setattr(ctl, 'rclone_cat', cat)
    monkeypatch.setattr(ctl, 'endpoint_listed', lambda ep: True)
    assert ctl.follow_drive('s', 'j', 'gpu-ep') == 0
    out = capsys.readouterr().out
    assert out.count('line1') == 1 and 'line2' in out and 'done' in out

    monkeypatch.setattr(ctl, 'rclone_cat', lambda path: None)
    monkeypatch.setattr(ctl, 'endpoint_listed', lambda ep: False)
    assert ctl.follow_drive('s', 'j', 'gpu-ep') == 99


def test_stop_releases_orphaned_endpoint(ctl, monkeypatch):
    listed = {'gpu-ep'}
    calls = []

    def colab(*args, **kw):
        calls.append(args)
        if args[:2] == ('stop', '-s'):
            listed.discard(args[2])
        return 0, 'Active assignments: 0'

    monkeypatch.setattr(ctl, 'colab', colab)
    monkeypatch.setattr(ctl, 'list_sessions', lambda: [('?', e) for e in listed])
    ctl.save_endpoint('thesis', 'gpu-ep')
    assert ctl.stop('thesis') == 0
    assert ('stop', '-s', 'thesis') in calls and ('stop', '-s', 'gpu-ep') in calls
    assert ctl.saved_endpoint('thesis') is None


def test_keepalive_pings_only_when_idle_and_not_during_exec(ctl, monkeypatch):
    calls = []
    monkeypatch.setattr(ctl, 'colab', lambda *a, **k: calls.append(a) or (0, ''))
    with ctl._EXEC_LOCK:  # the poller is executing: no ping is sent
        assert ctl.ping('s') is True and calls == []
    assert ctl.ping('s') is True and calls[-1][:3] == ('exec', '-s', 's')

    calls.clear()
    ctl._LAST_EXEC[0] = 0.0  # no exec for a long time
    ka = ctl.KeepAlive('s', every=1)
    ka.start()
    time.sleep(2.5)
    ka.stop()
    ka.join(5)
    assert ka.pings >= 1 and all(c[0] == 'exec' for c in calls)

    calls.clear()
    ctl._LAST_EXEC[0] = time.time() + 3600  # exec just happened: no ping
    ka = ctl.KeepAlive('s', every=1)
    ka.start()
    time.sleep(2.5)
    ka.stop()
    ka.join(5)
    assert ka.pings == 0 and calls == []


def test_ping_reports_lost_session(ctl, monkeypatch):
    monkeypatch.setattr(ctl, 'colab', lambda *a, **k: (1, "[colab] Session 's' not found."))
    assert ctl.ping('s') is False


def test_env_prefix_forwards_remote(ctl, monkeypatch):
    monkeypatch.delenv('THESIS_FINAL_REMOTE', raising=False)
    assert ctl.env_prefix() == ''
    monkeypatch.setenv('THESIS_FINAL_REMOTE', 'box:my runs')
    assert ctl.env_prefix() == "export THESIS_FINAL_REMOTE='box:my runs'; "
    assert ctl.jobs_remote('thesis', 'final') == 'box:my runs/jobs/thesis/final'


def test_follow_resends_params_until_a_call_runs_on_the_vm(ctl, monkeypatch):
    """Incident 2026-12-10: the first `colab exec` hung, the job parameters were dropped from the next call and the
    VM answered "job does not exist". The parameters must be sent again until one call has run on the VM."""
    params = {'cmd': 'true'}
    sent = []
    replies = iter([(124, ''), (0, '[vm] job j1 started\n'), (0, '__JOB_DONE_RC_0__\n')])
    monkeypatch.setattr(ctl, '_poller', lambda job, p, window: p)
    monkeypatch.setattr(ctl, 'exec_py', lambda session, code, *a, **k: (sent.append(code), next(replies))[1])
    monkeypatch.setattr(ctl.time, 'sleep', lambda s: None)
    assert ctl._follow('thesis', 'j1', params) == 0
    assert sent == [params, params, None]
