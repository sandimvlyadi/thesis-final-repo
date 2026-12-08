"""Run folders ``<yymmddHHMMSS>_<name>``. A run folder is never overwritten.

The timestamp uses a fixed time zone (``THESIS_FINAL_TZ``, default ``Asia/Jakarta``) rather than the system
clock, so that runs started on machines with different clocks (Colab uses UTC) sort consistently.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from omegaconf import DictConfig

from .config import ConfigError, load_saved_config, recipe_diff, save_config
from .paths import expand_path

RUN_TZ = ZoneInfo(os.environ.get('THESIS_FINAL_TZ', 'Asia/Jakarta'))
RUN_DIR_RE = re.compile(r'^\d{12}_[a-z0-9_-]+$')


def run_stamp(now: datetime | None = None) -> str:
    """12-digit prefix in ``RUN_TZ``."""
    now = now.astimezone(RUN_TZ) if now is not None else datetime.now(RUN_TZ)
    return now.strftime('%y%m%d%H%M%S')


def runs_root(cfg: DictConfig) -> Path:
    return expand_path(cfg.profile.runs_root)


def seed_dir(run_dir: Path, seed: int) -> Path:
    return run_dir / f's{seed}'


def prepare_run_dir(cfg: DictConfig, now: datetime | None = None) -> Path:
    """Create a new run folder, or open ``run.resume``; write ``config.yaml`` and ``env.json``.

    New run: fails if the folder already exists. Resume: the recipe must equal the saved ``config.yaml``
    (the machine profile may differ); the saved configuration is not overwritten.
    """
    from .env import collect_env

    root = runs_root(cfg)
    if cfg.run.resume:
        if not RUN_DIR_RE.match(cfg.run.resume):
            raise ConfigError(f'run.resume={cfg.run.resume!r} is not a run folder name <yymmddHHMMSS>_<name>')
        run_dir = root / cfg.run.resume
        saved = run_dir / 'config.yaml'
        if not saved.is_file():
            raise ConfigError(f'run.resume: {saved} does not exist')
        diff = recipe_diff(load_saved_config(saved), cfg)
        if diff:
            raise ConfigError(f'run.resume: recipe differs from the saved configuration at {diff}')
        env_path = run_dir / f'env_resume_{run_stamp(now)}.json'
    else:
        run_dir = root / f'{run_stamp(now)}_{cfg.run.name}'
        if run_dir.exists():
            raise ConfigError(f'Run folder already exists and will not be overwritten: {run_dir}')
        run_dir.mkdir(parents=True)
        save_config(cfg, run_dir / 'config.yaml')
        env_path = run_dir / 'env.json'
    env = collect_env() | {'profile': cfg.profile.name, 'device': cfg.profile.device, 'amp': cfg.profile.amp}
    env_path.write_text(json.dumps(env, indent=2))
    return run_dir
