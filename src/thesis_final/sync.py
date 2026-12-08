"""Push run folders to a remote (e.g. Google Drive) with rclone.

Active when ``profile.sync.enabled``. Called after every trained seed, after every OOF fold and after stages
4-6, so that an interrupted cloud session does not lose finished work. ``rclone copy`` only adds or updates
files at the destination (it never deletes). Destination = ``<profile.sync.remote>/<run folder name>``.

On failure: ``profile.sync.required`` -> error (stop the run); otherwise only a warning.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from omegaconf import DictConfig

from .paths import expand_path


class SyncError(RuntimeError):
    pass


def rclone_command(cfg: DictConfig, run_dir: Path) -> list[str]:
    s = cfg.profile.sync
    cmd = ['rclone']
    if s.rclone_config:
        cmd += ['--config', str(expand_path(s.rclone_config))]
    return [*cmd, 'copy', str(run_dir), f'{s.remote.rstrip("/")}/{run_dir.name}']


def push_run(cfg: DictConfig, run_dir: Path, log: Callable[[str], None] = print) -> bool:
    """``True`` if synced; ``False`` if sync is disabled or failed (and is not required)."""
    s = cfg.profile.sync
    if not s.enabled:
        return False
    cmd = rclone_command(cfg, run_dir)
    if shutil.which('rclone') is None:
        err = 'rclone is not installed'
    else:
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if r.returncode == 0:
            log(f'sync: {run_dir.name} -> {cmd[-1]}')
            return True
        err = f'rclone exited with {r.returncode}: {r.stderr.strip()[-500:]}'
    if s.required:
        raise SyncError(f'required sync failed ({cmd[-1]}): {err}')
    log(f'WARNING: sync failed ({cmd[-1]}): {err}')
    return False
