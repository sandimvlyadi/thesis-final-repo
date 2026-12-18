"""Where the app finds data and runs: the same settings as the pipeline (profile ``local`` and ``.env``)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from thesis_final.config import compose
from thesis_final.paths import expand_path


@dataclass(frozen=True)
class Settings:
    be_root: Path  # .../SvdH_Scoring/SvdH_BE_Scoring
    runs_root: Path
    joints: tuple[str, ...]
    classes: tuple[int, ...]
    default_run: str | None  # THESIS_APP_DEFAULT_RUN: run folder name selected first
    validation_dir: Path  # THESIS_APP_VALIDATION_DIR: priority list, model outputs and database (not in git)
    dev_user: str | None  # THESIS_APP_DEV_USER: local trial account used without login (never set on the server)
    cookie_secure: bool  # THESIS_APP_COOKIE_SECURE=1: login cookie only over HTTPS (set on the server)
    contact: str | None = None  # THESIS_APP_CONTACT: researcher contact for the consent text (not in git)


class SettingsError(ValueError):
    pass


def load_settings() -> Settings:
    cfg = compose(['profile=local'])
    secure = os.environ.get('THESIS_APP_COOKIE_SECURE', '') not in ('', '0', 'false')
    if os.environ.get('THESIS_APP_DEV_USER') and secure:
        # HTTPS cookies mean a server; the trial account without login must never run there
        raise SettingsError('THESIS_APP_DEV_USER is set together with THESIS_APP_COOKIE_SECURE: refusing to start')
    runs_root = expand_path(os.environ.get('THESIS_APP_RUNS_ROOT') or cfg.profile.runs_root)
    return Settings(
        be_root=expand_path(cfg.profile.data_root),
        runs_root=runs_root,
        joints=tuple(cfg.data.joints),
        classes=tuple(int(c) for c in cfg.data.classes),
        default_run=os.environ.get('THESIS_APP_DEFAULT_RUN') or None,
        validation_dir=expand_path(os.environ.get('THESIS_APP_VALIDATION_DIR') or str(runs_root / 'validation')),
        dev_user=os.environ.get('THESIS_APP_DEV_USER') or None,
        cookie_secure=secure,
        contact=(os.environ.get('THESIS_APP_CONTACT') or '').strip() or None,
    )
