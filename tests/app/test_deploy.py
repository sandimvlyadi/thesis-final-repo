"""What the server deployment relies on: the database backup, the guard against the trial account on a server, and
the app commit inside a container."""

from __future__ import annotations

import gzip
import importlib.util
import os
import sqlite3
import time
from pathlib import Path

import pytest

import settings
from validation.store import Store

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('backup_validation', REPO / 'scripts' / 'backup_validation.py')
backup_validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup_validation)


def test_backup_is_a_consistent_copy_and_old_copies_go(tmp_path):
    db = Store(tmp_path / 'v.sqlite')
    db.create_user('ahli', 'Ahli', '!', 'expert')
    out = tmp_path / 'backups'
    out.mkdir()
    old = out / 'validation_20000101_000000.sqlite.gz'
    old.write_bytes(b'')
    os.utime(old, (time.time() - 40 * 86400,) * 2)
    path = backup_validation.backup(db.path, out, keep_days=30)
    assert not old.exists() and path.exists()
    restored = tmp_path / 'r.sqlite'
    restored.write_bytes(gzip.decompress(path.read_bytes()))
    con = sqlite3.connect(restored)
    assert con.execute('SELECT username FROM users').fetchall() == [('ahli',)]
    con.close()


def test_trial_account_is_refused_on_a_server(monkeypatch):
    monkeypatch.setenv('THESIS_APP_DEV_USER', 'uji')
    monkeypatch.setenv('THESIS_APP_COOKIE_SECURE', '1')
    with pytest.raises(settings.SettingsError):
        settings.load_settings()
    monkeypatch.delenv('THESIS_APP_COOKIE_SECURE')
    assert settings.load_settings().dev_user == 'uji'


def test_app_commit_from_the_image(monkeypatch):
    pytest.importorskip('streamlit')
    from validation import web

    web.app_commit.clear()
    monkeypatch.setenv('THESIS_APP_COMMIT', 'abc123def456')
    assert web.app_commit() == 'abc123def456'
    web.app_commit.clear()
