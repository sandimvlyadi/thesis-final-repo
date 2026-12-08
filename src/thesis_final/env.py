"""Machine profile detection, pre-run environment checks, and the ``env.json`` record."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

from omegaconf import DictConfig

from .paths import expand_path

# Image splits needed by each stage (stages 5-6 only read logits, not images).
STAGE_SPLITS: dict[int, tuple[str, ...]] = {
    1: ('train', 'val', 'test'),  # can be narrowed with --splits
    2: ('train',),
    3: ('train', 'val'),
    4: ('val', 'test'),
    5: (),
    6: (),
}


def detect_profile() -> str:
    """Guess the machine profile: ``colab``, ``gpu`` (CUDA available) or ``local`` (CPU)."""
    if 'COLAB_RELEASE_TAG' in os.environ or 'COLAB_GPU' in os.environ:  # set by the Colab runtime
        return 'colab'
    import torch

    return 'gpu' if torch.cuda.is_available() else 'local'


def resolve_device(device: str) -> str:
    """``auto`` -> ``cuda`` when available, otherwise ``cpu`` (``mps`` is never chosen automatically)."""
    if device != 'auto':
        return device
    import torch

    return 'cuda' if torch.cuda.is_available() else 'cpu'


def device_available(device: str) -> bool:
    import torch

    if device == 'cpu':
        return True
    if device == 'cuda':
        return torch.cuda.is_available()
    if device == 'mps':
        return torch.backends.mps.is_available()
    return False


# ------------------------------------------------------------------ checks


@dataclass
class CheckReport:
    lines: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    split_counts: dict[str, int | None] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def info(self, msg: str) -> None:
        self.lines.append(f'  ok    {msg}')

    def warn(self, msg: str) -> None:
        self.lines.append(f'  info  {msg}')

    def fail(self, msg: str) -> None:
        self.lines.append(f'  FAIL  {msg}')
        self.errors.append(msg)

    def render(self) -> str:
        status = 'PASSED' if self.ok else f'FAILED ({len(self.errors)} problem(s))'
        return '\n'.join([*self.lines, f'Environment check: {status}'])


def count_split(cfg: DictConfig, split: str) -> int | None:
    """Number of records (image + score) in a split; ``None`` if the annotation file is missing."""
    from .data.records import load_records

    root = expand_path(cfg.profile.data_root)
    if not (root / split / cfg.data.annotation_file).is_file():
        return None
    return len(
        load_records(
            root,
            split,
            list(cfg.data.joints),
            cfg.data.annotation_file,
            cfg.data.score_key_prefix,
            tuple(cfg.data.image_exts),
        )
    )


def check_environment(
    cfg: DictConfig,
    stage: int | None = None,
    splits: list[str] | None = None,
    contract: bool = True,
) -> CheckReport:
    """Check the data folder, completeness of the required splits, the device, and the backbone contract.

    A split is complete when its record count equals ``data.expected_counts``. In smoke-test mode
    (``data.limit > 0``) at least one record per required split is enough.
    """
    r = CheckReport()
    p = cfg.profile
    r.info(f'profile {p.name}: device={p.device}, amp={p.amp}, workers={p.workers}')

    # device
    if device_available(p.device):
        r.info(f'device {p.device} is available')
    else:
        r.fail(f'device {p.device} is not available on this machine')

    # data
    needed = tuple(splits) if splits is not None else (STAGE_SPLITS[stage] if stage else tuple(cfg.data.splits))
    unknown = [s for s in needed if s not in cfg.data.splits]
    if unknown:
        r.fail(f'unknown split(s): {unknown}')
        needed = tuple(s for s in needed if s in cfg.data.splits)
    root = expand_path(p.data_root)
    smoke = cfg.data.limit > 0
    if not root.is_dir():
        msg = f'data folder does not exist: {root}'
        if needed:
            r.fail(msg)
        else:
            r.warn(msg + ' (not needed for this stage)')
    else:
        r.info(f'data folder: {root}')
        for split in cfg.data.splits:
            n = count_split(cfg, split)
            r.split_counts[split] = n
            expected = cfg.data.expected_counts.get(split)
            if n is None:
                state, complete, usable = 'annotation file missing', False, False
            else:
                complete = expected is not None and n == expected
                usable = complete or (smoke and n > 0)
                state = f'{n} records (expected {expected})' + ('' if complete else ' INCOMPLETE')
            if split not in needed:
                r.warn(f'split {split}: {state} (not needed)')
            elif complete:
                r.info(f'split {split}: {state}')
            elif usable:
                r.warn(f'split {split}: {state}; allowed in smoke-test mode data.limit={cfg.data.limit}')
            else:
                hint = '' if smoke else '; for a smoke test set data.limit>0'
                r.fail(f'split {split}: {state}{hint}')

    # synchronisation
    if p.sync.enabled:
        report = r.fail if p.sync.required else r.warn
        if shutil.which('rclone') is None:
            report('rclone is not installed (needed to sync run folders)')
        elif p.sync.rclone_config and not expand_path(p.sync.rclone_config).is_file():
            report(f'rclone config does not exist: {p.sync.rclone_config}')
        else:
            r.info(f'syncing to {p.sync.remote}')

    # backbone contract
    if contract:
        from .models.registry import check_contract

        try:
            check_contract(cfg.backbone, num_classes=len(cfg.data.classes))
            b = cfg.backbone
            r.info(
                f'backbone contract {b.name}: [B,{b.in_channels},{b.input_size},{b.input_size}] '
                f'-> [B,{len(cfg.data.classes)}]'
            )
        except Exception as exc:  # noqa: BLE001 - report it, do not hide it
            r.fail(f'backbone contract {cfg.backbone.name}: {exc}')
    return r


# ------------------------------------------------------------------ env.json

_PACKAGES = {
    'torchvision': 'torchvision',
    'timm': 'timm',
    'albumentations': 'albumentations',
    'numpy': 'numpy',
    'cv2': 'cv2',
    'sklearn': 'sklearn',
    'scipy': 'scipy',
    'pandas': 'pandas',
    'omegaconf': 'omegaconf',
}


def collect_env() -> dict:
    """Record the actual software and hardware environment of a run."""
    import torch

    env: dict = {
        'python': sys.version,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    for key, module in _PACKAGES.items():
        try:
            env[key] = importlib.import_module(module).__version__
        except Exception:  # noqa: BLE001 - an optional package may be missing or broken
            env[key] = None
    if shutil.which('nvidia-smi'):
        try:
            env['nvidia_smi'] = subprocess.run(
                ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            env['nvidia_smi'] = None
    return env
