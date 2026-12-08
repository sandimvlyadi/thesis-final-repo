"""Run folders <yymmddHHMMSS>_<name> in a fixed time zone, never overwritten, safe resume."""

import json
from datetime import UTC, datetime

import pytest

from thesis_final.config import ConfigError, compose
from thesis_final.runs import prepare_run_dir, run_stamp


def test_stamp_uses_run_time_zone_not_system_clock():
    utc = datetime(2026, 12, 5, 17, 30, 9, tzinfo=UTC)  # = 2026-12-06 00:30:09 UTC+7
    assert run_stamp(utc) == '261206003009'


def _cfg(tmp_path, *extra):
    return compose(['profile=local', f'profile.runs_root={tmp_path}', *extra])


def test_new_run_dir(tmp_path):
    now = datetime(2026, 12, 5, 17, 30, 9, tzinfo=UTC)
    run_dir = prepare_run_dir(_cfg(tmp_path), now=now)
    assert run_dir.name == '261206003009_resnet34'
    assert (run_dir / 'config.yaml').is_file()
    env = json.loads((run_dir / 'env.json').read_text())
    assert env['albumentations'] and env['torch'] and env['profile'] == 'local'
    with pytest.raises(ConfigError, match='not be overwritten'):
        prepare_run_dir(_cfg(tmp_path), now=now)


def test_custom_name(tmp_path):
    run_dir = prepare_run_dir(_cfg(tmp_path, 'run.name=try-1'))
    assert run_dir.name.endswith('_try-1') and len(run_dir.name.split('_')[0]) == 12


def test_resume_requires_same_recipe(tmp_path):
    now = datetime(2026, 12, 5, 17, 30, 9, tzinfo=UTC)
    name = prepare_run_dir(_cfg(tmp_path), now=now).name
    # different profile, same recipe -> allowed
    assert prepare_run_dir(_cfg(tmp_path, f'run.resume={name}', 'profile.workers=0')).name == name
    with pytest.raises(ConfigError, match='train.lr'):
        prepare_run_dir(_cfg(tmp_path, f'run.resume={name}', 'train.lr=1e-3'))
    with pytest.raises(ConfigError, match='does not exist'):
        prepare_run_dir(_cfg(tmp_path, 'run.resume=261206000000_resnet34'))
