"""A run's own recipe (``config.yaml``), so that every step uses the settings that run was trained with."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from thesis_final.config import compose
from thesis_final.predict.core import model_config


@dataclass(frozen=True)
class Recipe:
    input_size: int
    resize_mode: str
    resize_impl: str
    in_channels: int
    normalize: str
    augment_name: str
    augment_steps: tuple[dict[str, Any], ...]  # name, p, params (as in the run's config)
    logit_adjust_tau: float
    cfg: DictConfig  # the merged run configuration (profile ``local``)


def load_recipe(run_path: Path) -> Recipe:
    cfg = model_config(run_path, compose(['profile=local']))
    steps = OmegaConf.to_container(cfg.augment.steps, resolve=True) or []
    return Recipe(
        input_size=int(cfg.backbone.input_size),
        resize_mode=str(cfg.preprocess.resize_mode),
        resize_impl=str(cfg.preprocess.resize_impl),
        in_channels=int(cfg.backbone.in_channels),
        normalize=str(cfg.backbone.normalize),
        augment_name=str(cfg.groups.augment),
        augment_steps=tuple(steps),
        logit_adjust_tau=float(cfg.train.logit_adjust_tau),
        cfg=cfg,
    )
