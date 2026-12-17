"""Configuration system: layered YAML files validated against a dataclass schema (OmegaConf).

Composition order (later layers override earlier ones):

1. the dataclass schema ``Config`` (types and the set of valid keys)
2. ``configs/final.yaml`` (defaults = the final model)
3. the selected group files: ``configs/backbone/<b>.yaml`` -> ``backbone``,
   ``configs/augment/<a>.yaml`` -> ``augment``, ``configs/profile/<p>.yaml`` -> ``profile``
4. dotted command-line overrides (``train.lr=3e-4``)

A group is selected on the command line by catalogue name (``backbone=vit_small``) or by path
(``backbone=/path/to/entry.yaml``). A profile can only write keys under ``profile.*`` (the schema rejects
anything else), so a machine profile can never change the training recipe.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from .paths import CONFIG_DIR, expand_path

GROUPS = {'backbone': 'backbone', 'augment': 'augment', 'profile': 'profile'}
# Words that YAML 1.1 reads as booleans; for string fields the raw word is kept.
_YAML11_BOOL_WORDS = {'y', 'yes', 'n', 'no', 'on', 'off', 'true', 'false'}
_RUN_NAME_RE = re.compile(r'^[a-z0-9_-]+$')


class ConfigError(ValueError):
    """Invalid configuration; raised before a run starts."""


# ------------------------------------------------------------------ schema


@dataclass
class GroupsCfg:
    backbone: str = 'resnet34'
    augment: str = 'strong'
    profile: str = 'auto'


@dataclass
class RunCfg:
    name: str | None = None
    resume: str | None = None
    seeds: list[int] = field(default_factory=lambda: [42, 1337, 2026])


@dataclass
class DataCfg:
    annotation_file: str = '_annotation_be_scores.json'
    splits: list[str] = field(default_factory=lambda: ['train', 'val', 'test'])
    image_exts: list[str] = field(default_factory=lambda: ['.bmp', '.png'])
    joints: list[str] = field(default_factory=list)
    score_key_prefix: str = 'BE_'
    classes: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 5])
    expected_counts: dict[str, int] = field(default_factory=dict)
    limit: int = 0
    preload: bool = True


@dataclass
class PreprocessCfg:
    resize_mode: str = 'stretch'
    resize_impl: str = 'x86'


@dataclass
class OofCfg:
    folds: int = 5
    fold_seed: int = 42
    augment: str = 'base'
    aug_seed_base: int = 42
    batch_size: int = 64
    min_epochs: int = 30
    min_steps: int = 1000
    lr: float = 1e-4
    weight_decay: float = 1e-3
    eta_min: float = 1e-6
    logit_adjust_tau: float = 1.0
    workers: int = 2
    use_catalog_schedule: bool = True


@dataclass
class ConfidenceSplitCfg:
    mode: str = 'off'
    path: str | None = None
    md5: str | None = None
    quantile: float = 0.15
    low_weight: float = 0.25
    oof: OofCfg = field(default_factory=OofCfg)


@dataclass
class TrainCfg:
    optimizer: str = 'adamw'
    lr: float = 1e-4
    weight_decay: float = 1e-3
    batch_size: int = 32
    epochs: int = 50
    min_steps: int = 2000
    eta_min_factor: float = 0.01
    warmup_start_factor: float = 1e-3
    layer_decay: float | None = None
    warmup: float | None = None
    logit_adjust_tau: float = 1.0
    monitor: str = 'qwk'
    seed_aug: bool = True
    drop_last: bool = False
    workers: int = 4
    # appendix comparisons only (RUNBOOK section 12); the defaults are the final model
    head: str = 'softmax'  # softmax | corn | softmax_corn
    corn_weight: float = 0.5  # weight of the auxiliary CORN loss (softmax_corn)
    class_weight: str = 'none'  # none | inv_freq
    sampler: str = 'shuffle'  # shuffle | balanced (with replacement, 1 / n_c)


@dataclass
class TGridCfg:
    start: float = 0.4
    stop: float = 2.8
    step: float = 0.1


@dataclass
class CalibrateCfg:
    split: str = 'alternate'
    t_grid: TGridCfg = field(default_factory=TGridCfg)
    alpha: float = 0.10
    grouping: str = 'dgcp'
    groups: list[list[int]] = field(default_factory=lambda: [[0], [1], [2, 3, 5]])  # SvdH grades, by severity
    min_class_n: int = 100
    score_tol: float = 1e-9
    # appendix comparisons only (RUNBOOK section 11); the defaults are the final model
    method: str = 'ts'  # ts | none (T = 1) | vector (vector scaling)
    score: str = 'aps'  # aps | lac | raps
    output: str = 'range'  # range [min, max] | set (the raw set)
    raps_lambda: float = 0.01
    raps_kreg: int = 1


@dataclass
class InferCfg:
    batch_size: int = 32


@dataclass
class EvaluateCfg:
    ece_bins: int = 15
    n_boot: int = 0


@dataclass
class FiguresCfg:
    """Thesis figures written to <run>/figures after stages 5-6; never part of the recipe."""

    enabled: bool = True
    formats: list[str] = field(default_factory=lambda: ['pdf', 'png'])
    dpi: int = 300
    width_cm: float = 14.0
    font: str = 'Times New Roman'
    decimal_comma: bool = True


@dataclass
class BackboneCfg:
    name: str = '???'
    source: str = 'timm'
    timm_name: str | None = None
    builder: str | None = None
    pretrained: str = 'imagenet'
    input_size: int = 224
    in_channels: int = 1
    normalize: str = 'none'
    layer_decay: float = 1.0
    warmup: float = 0.0
    timm_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class AugStepCfg:
    name: str = '???'
    p: float = 0.5
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AugmentCfg:
    name: str = '???'
    steps: list[AugStepCfg] = field(default_factory=list)


@dataclass
class SyncCfg:
    enabled: bool = False
    required: bool = False
    remote: str | None = None
    rclone_config: str | None = None


@dataclass
class SetupCfg:
    data_bundle: str | None = None
    data_bundle_sha256: str | None = None  # must match before the bundle is extracted
    extract_to: str | None = None


@dataclass
class ProfileCfg:
    """Where and how a run executes; never part of the recipe."""

    name: str = '???'
    device: str = 'auto'
    amp: bool = False
    workers: int = 0
    data_root: str = '???'
    runs_root: str = 'runs'
    sync: SyncCfg = field(default_factory=SyncCfg)
    setup: SetupCfg = field(default_factory=SetupCfg)


@dataclass
class Config:
    groups: GroupsCfg = field(default_factory=GroupsCfg)
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    preprocess: PreprocessCfg = field(default_factory=PreprocessCfg)
    confidence_split: ConfidenceSplitCfg = field(default_factory=ConfidenceSplitCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    infer: InferCfg = field(default_factory=InferCfg)
    calibrate: CalibrateCfg = field(default_factory=CalibrateCfg)
    evaluate: EvaluateCfg = field(default_factory=EvaluateCfg)
    figures: FiguresCfg = field(default_factory=FiguresCfg)
    backbone: BackboneCfg = field(default_factory=BackboneCfg)
    augment: AugmentCfg = field(default_factory=AugmentCfg)
    profile: ProfileCfg = field(default_factory=ProfileCfg)


# ------------------------------------------------------------------ composition


def _group_file(group: str, choice: str, config_dir: Path) -> Path:
    if choice.endswith(('.yaml', '.yml')) or '/' in choice:
        path = expand_path(choice)
    else:
        path = config_dir / GROUPS[group] / f'{choice}.yaml'
    if not path.is_file():
        available = sorted(p.stem for p in (config_dir / GROUPS[group]).glob('*.yaml'))
        raise ConfigError(f'{group}={choice!r}: file {path} does not exist. Available: {available}')
    return path


def _split_overrides(overrides: list[str]) -> tuple[dict[str, str], list[tuple[str, str]]]:
    groups, dotted = {}, []
    for item in overrides:
        if '=' not in item:
            raise ConfigError(f'Override {item!r} must have the form key=value')
        key, value = item.split('=', 1)
        key = key.strip()
        if not key:
            raise ConfigError(f'Override {item!r} has no key')
        if key in GROUPS:
            groups[key] = value.strip()
        else:
            dotted.append((key, value))
    return groups, dotted


def _apply_dotted(cfg: DictConfig, dotted: list[tuple[str, str]]) -> DictConfig:
    for key, raw in dotted:
        current = OmegaConf.select(cfg, key, default=_MISSING_KEY)
        if current is _MISSING_KEY and not _parent_is_open_dict(cfg, key):
            raise ConfigError(f'Unknown key: {key}')
        if isinstance(current, str) and raw.strip().lower() in _YAML11_BOOL_WORDS:
            value: Any = raw.strip()  # mode=off stays 'off', not False
        else:
            value = OmegaConf.from_dotlist([f'_v={raw}'])['_v']
        try:
            cfg = OmegaConf.merge(cfg, _nested(key, value))
        except Exception as exc:  # omegaconf ValidationError and friends
            raise ConfigError(f'Override {key}={raw!r} rejected: {exc}') from exc
    return cfg


_MISSING_KEY = object()


def _parent_is_open_dict(cfg: DictConfig, key: str) -> bool:
    """New keys are only allowed inside free-form dicts (e.g. backbone.timm_kwargs.img_size)."""
    parent_key, _, _ = key.rpartition('.')
    if not parent_key:
        return False
    parent = OmegaConf.select(cfg, parent_key, default=None)
    return parent_key.endswith(('timm_kwargs', 'expected_counts')) and isinstance(parent, DictConfig)


def _nested(key: str, value: Any) -> dict:
    out: dict = {}
    node = out
    parts = key.split('.')
    for part in parts[:-1]:
        node[part] = {}
        node = node[part]
    node[parts[-1]] = value
    return out


def load_group(group: str, choice: str, config_dir: Path | None = None) -> DictConfig:
    """Load one group file (e.g. the augmentation preset of the stage-2 OOF models) against its schema."""
    path = _group_file(group, choice, Path(config_dir) if config_dir else CONFIG_DIR)
    schema = {'backbone': BackboneCfg, 'augment': AugmentCfg, 'profile': ProfileCfg}[group]
    try:
        return OmegaConf.merge(OmegaConf.structured(schema), OmegaConf.load(path))
    except Exception as exc:
        raise ConfigError(f'{path} does not match the {group} schema: {exc}') from exc


def compose(overrides: list[str] | None = None, config_dir: Path | None = None) -> DictConfig:
    """Compose the resolved configuration and validate it. Fails fast with ``ConfigError``."""
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR
    group_choices, dotted = _split_overrides(list(overrides or []))

    try:
        cfg = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.load(config_dir / 'final.yaml'))
    except Exception as exc:
        raise ConfigError(f'configs/final.yaml does not match the schema: {exc}') from exc

    for group, choice in group_choices.items():
        cfg.groups[group] = choice
    if cfg.groups.profile == 'auto':
        from .env import detect_profile

        cfg.groups.profile = detect_profile()

    for group in GROUPS:
        path = _group_file(group, cfg.groups[group], config_dir)
        try:
            cfg = OmegaConf.merge(cfg, {group: OmegaConf.load(path)})
        except Exception as exc:
            raise ConfigError(f'{path} does not match the {group} schema: {exc}') from exc

    cfg = _apply_dotted(cfg, dotted)
    try:
        OmegaConf.resolve(cfg)  # environment-variable interpolations in profiles
    except Exception as exc:
        raise ConfigError(f'Cannot resolve configuration: {exc}') from exc
    cfg = resolve(cfg)
    validate(cfg)
    return cfg


def resolve(cfg: DictConfig) -> DictConfig:
    """Fill derived values so that the saved configuration is self-contained."""
    from .env import resolve_device

    if cfg.run.name is None:
        cfg.run.name = cfg.backbone.name
    if cfg.train.layer_decay is None:
        cfg.train.layer_decay = cfg.backbone.layer_decay
    if cfg.train.warmup is None:
        cfg.train.warmup = cfg.backbone.warmup
    cfg.profile.device = resolve_device(cfg.profile.device)
    if cfg.profile.device != 'cuda':
        cfg.profile.amp = False  # mixed precision is only used on CUDA
    return cfg


# ------------------------------------------------------------------ validation


def _one_of(errors: list[str], key: str, value: Any, allowed: tuple) -> None:
    if value not in allowed:
        errors.append(f'{key}={value!r} is invalid; choose one of {list(allowed)}')


def validate(cfg: DictConfig, check_cs_path: bool = True) -> None:
    """Reject invalid combinations before a run starts. All errors are collected and reported at once."""
    e: list[str] = []

    # run
    if not _RUN_NAME_RE.match(str(cfg.run.name)):
        e.append(f'run.name={cfg.run.name!r}: only lowercase letters, digits, - and _')
    seeds = list(cfg.run.seeds)
    if not seeds:
        e.append('run.seeds is empty')
    if len(set(seeds)) != len(seeds):
        e.append(f'run.seeds contains duplicates: {seeds}')

    # data
    if list(cfg.data.classes) != sorted(set(cfg.data.classes)):
        e.append(f'data.classes must be unique and sorted: {list(cfg.data.classes)}')
    if len(cfg.data.classes) != 5:
        e.append('data.classes must list 5 grades (the model has a 5-way softmax head)')
    if len(cfg.data.joints) != 16 or len(set(cfg.data.joints)) != 16:
        e.append('data.joints must list 16 unique joints')
    if cfg.data.limit < 0:
        e.append('data.limit must be >= 0')
    for split in cfg.data.splits:
        if cfg.data.limit == 0 and split not in cfg.data.expected_counts:
            e.append(f'data.expected_counts has no entry for split {split!r}')

    # preprocess
    _one_of(e, 'preprocess.resize_mode', cfg.preprocess.resize_mode, ('stretch', 'pad_square'))
    _one_of(e, 'preprocess.resize_impl', cfg.preprocess.resize_impl, ('x86', 'opencv'))

    # backbone contract
    b = cfg.backbone
    _one_of(e, 'backbone.source', b.source, ('timm', 'custom'))
    if b.source == 'timm' and not b.timm_name:
        e.append('backbone.source=timm requires backbone.timm_name')
    if b.source == 'custom':
        if not b.builder or ':' not in b.builder:
            e.append('backbone.source=custom requires backbone.builder of the form <module>:<function>')
        else:
            mod, fn = b.builder.split(':', 1)
            try:
                if not callable(getattr(importlib.import_module(mod), fn, None)):
                    e.append(f'backbone.builder {b.builder!r}: function not found')
            except ImportError as exc:
                e.append(f'backbone.builder {b.builder!r}: module cannot be imported ({exc})')
    if b.pretrained not in ('imagenet', 'none') and not expand_path(b.pretrained).is_file():
        e.append(f'backbone.pretrained={b.pretrained!r}: neither imagenet/none nor an existing file')
    if b.input_size <= 0:
        e.append('backbone.input_size must be > 0')
    _one_of(e, 'backbone.in_channels', b.in_channels, (1, 3))
    _one_of(e, 'backbone.normalize', b.normalize, ('none', 'imagenet'))
    if b.normalize == 'imagenet' and b.in_channels != 3:
        e.append('backbone.normalize=imagenet requires in_channels=3 (per-channel RGB mean/std)')
    if 'img_size' in b.timm_kwargs and b.timm_kwargs['img_size'] != b.input_size:
        e.append(f'backbone.timm_kwargs.img_size={b.timm_kwargs["img_size"]} != input_size={b.input_size}')

    # augment
    if cfg.augment.steps:
        import albumentations as A

        for i, step in enumerate(cfg.augment.steps):
            if not isinstance(getattr(A, step.name, None), type):
                e.append(f'augment.steps[{i}].name={step.name!r} is not an albumentations transform')
            if not 0.0 <= step.p <= 1.0:
                e.append(f'augment.steps[{i}].p={step.p} is outside [0, 1]')

    # confidence-split
    cs = cfg.confidence_split
    _one_of(e, 'confidence_split.mode', cs.mode, ('off', 'load', 'compute'))
    if cs.mode == 'load' and not cs.path:
        e.append('confidence_split.mode=load requires confidence_split.path')
    if check_cs_path and cs.mode == 'load' and cs.path and not expand_path(cs.path).is_file():
        e.append(f'confidence_split.path={cs.path!r} does not exist')
    if cs.md5 is not None and not re.fullmatch(r'[0-9a-f]{32}', cs.md5):
        e.append(f'confidence_split.md5={cs.md5!r} is not a hexadecimal MD5 digest')
    if not 0.0 < cs.quantile < 1.0:
        e.append('confidence_split.quantile must be in (0, 1)')
    if not 0.0 < cs.low_weight <= 1.0:
        e.append('confidence_split.low_weight must be in (0, 1]')
    if cs.oof.folds < 2:
        e.append('confidence_split.oof.folds must be >= 2')
    if cs.oof.batch_size < 1 or cs.oof.min_epochs < 1 or cs.oof.workers < 0 or cs.oof.lr <= 0:
        e.append('confidence_split.oof: batch_size and min_epochs must be >= 1, workers >= 0, lr > 0')
    if cs.mode == 'compute' and not (CONFIG_DIR / 'augment' / f'{cs.oof.augment}.yaml').is_file():
        e.append(f'confidence_split.oof.augment={cs.oof.augment!r}: preset does not exist')

    # train
    t = cfg.train
    _one_of(e, 'train.optimizer', t.optimizer, ('adamw',))
    _one_of(e, 'train.monitor', t.monitor, ('qwk', 'bacc4'))
    for key in ('lr', 'batch_size', 'epochs'):
        if t[key] <= 0:
            e.append(f'train.{key} must be > 0')
    if t.weight_decay < 0 or t.min_steps < 0:
        e.append('train.weight_decay and train.min_steps must be >= 0')
    if t.workers < 0:
        e.append('train.workers must be >= 0')
    if t.logit_adjust_tau < 0:
        e.append('train.logit_adjust_tau must be >= 0 (0 = off)')
    if not 0.0 < t.layer_decay <= 1.0:
        e.append('train.layer_decay must be in (0, 1]')
    if not 0.0 <= t.warmup < 1.0:
        e.append('train.warmup must be in [0, 1) (fraction of epochs)')
    _one_of(e, 'train.head', t.head, ('softmax', 'corn', 'softmax_corn'))
    _one_of(e, 'train.class_weight', t.class_weight, ('none', 'inv_freq'))
    _one_of(e, 'train.sampler', t.sampler, ('shuffle', 'balanced'))
    if t.corn_weight < 0:
        e.append('train.corn_weight must be >= 0')

    # infer
    if cfg.infer.batch_size <= 0:
        e.append('infer.batch_size must be > 0')

    # calibrate
    c = cfg.calibrate
    _one_of(e, 'calibrate.split', c.split, ('alternate',))
    _one_of(e, 'calibrate.grouping', c.grouping, ('dgcp', 'mondrian_grade', 'marginal'))
    if c.grouping == 'dgcp':
        flat = [g for grp in c.groups for g in grp]
        if sorted(flat) != sorted(cfg.data.classes) or len(flat) != len(set(flat)) or any(not grp for grp in c.groups):
            e.append(
                f'calibrate.groups must split data.classes {list(cfg.data.classes)} into non-empty disjoint '
                f'groups: {[list(g) for g in c.groups]}'
            )
        if c.min_class_n < 1:
            e.append('calibrate.min_class_n must be >= 1')
    if not 0.0 < c.alpha < 1.0:
        e.append('calibrate.alpha must be in (0, 1)')
    if not (0 < c.t_grid.start <= c.t_grid.stop and c.t_grid.step > 0):
        e.append('calibrate.t_grid requires 0 < start <= stop and step > 0')
    if not 0.0 <= c.score_tol < 1e-6:
        e.append('calibrate.score_tol must be in [0, 1e-6) (default 1e-9 = exact boundary)')
    _one_of(e, 'calibrate.method', c.method, ('ts', 'none', 'vector'))
    _one_of(e, 'calibrate.score', c.score, ('aps', 'lac', 'raps'))
    _one_of(e, 'calibrate.output', c.output, ('range', 'set'))
    if c.raps_lambda < 0 or c.raps_kreg < 0:
        e.append('calibrate.raps_lambda and calibrate.raps_kreg must be >= 0')

    # evaluate
    if cfg.evaluate.ece_bins <= 0 or cfg.evaluate.n_boot < 0:
        e.append('evaluate.ece_bins must be > 0 and evaluate.n_boot >= 0')

    # figures
    f = cfg.figures
    if not f.formats or any(x not in ('pdf', 'png', 'svg') for x in f.formats):
        e.append(f'figures.formats={list(f.formats)} is invalid; use one or more of [pdf, png, svg]')
    if f.dpi <= 0 or f.width_cm <= 0:
        e.append('figures.dpi and figures.width_cm must be > 0')

    # profile
    p = cfg.profile
    _one_of(e, 'profile.device', p.device, ('cpu', 'cuda', 'mps'))
    if p.workers < 0:
        e.append('profile.workers must be >= 0')
    if p.sync.required and not p.sync.enabled:
        e.append('profile.sync.required=true requires profile.sync.enabled=true')
    if p.sync.enabled and not p.sync.remote:
        e.append('profile.sync.enabled=true requires profile.sync.remote')

    if e:
        raise ConfigError('Invalid configuration:\n  - ' + '\n  - '.join(e))


# ------------------------------------------------------------------ save / load


def to_yaml(cfg: DictConfig) -> str:
    return OmegaConf.to_yaml(cfg, resolve=True)


def save_config(cfg: DictConfig, path: Path) -> None:
    Path(path).write_text(to_yaml(cfg))


def load_saved_config(path: Path) -> DictConfig:
    """Load a run's (already resolved) ``config.yaml`` and validate it against the schema.

    ``confidence_split.path`` is not checked: it belongs to the machine that created the run, and resuming
    uses the copy of the CSV stored in the run folder.
    """
    cfg = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.load(path))
    validate(cfg, check_cs_path=False)
    return cfg


# confidence_split.path differs per machine; resuming uses the CSV copy in the run folder (MD5 recorded);
# figures only changes how the results are drawn
RECIPE_EXCLUDE = ('profile', 'groups.profile', 'run.resume', 'confidence_split.path', 'figures')


def recipe_diff(a: DictConfig, b: DictConfig) -> list[str]:
    """Recipe keys that differ (machine profile and ``run.resume`` are ignored)."""

    def flat(cfg: DictConfig) -> dict[str, Any]:
        out: dict[str, Any] = {}

        def walk(node: Any, prefix: str) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    walk(v, f'{prefix}.{k}' if prefix else str(k))
            else:
                out[prefix] = node

        walk(OmegaConf.to_container(cfg, resolve=True), '')
        return {k: v for k, v in out.items() if not any(k == x or k.startswith(x + '.') for x in RECIPE_EXCLUDE)}

    fa, fb = flat(a), flat(b)
    return sorted(k for k in fa.keys() | fb.keys() if fa.get(k, _MISSING_KEY) != fb.get(k, _MISSING_KEY))
