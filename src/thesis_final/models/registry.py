"""Model construction from backbone catalogue entries (``configs/backbone/*.yaml``).

Contract of every entry: it accepts ``[B, in_channels, input_size, input_size]`` and returns 5 logits
(softmax head). ``source: timm`` uses ``timm.create_model``; ``source: custom`` calls
``builder: <module>:<function>`` with signature ``fn(cfg, num_classes, pretrained) -> nn.Module``.
"""

from __future__ import annotations

import importlib
from typing import Any

from omegaconf import DictConfig, OmegaConf

from ..paths import expand_path


def _as_dict(cfg: Any) -> dict:
    return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)


def build_model(backbone: DictConfig | dict, num_classes: int = 5, pretrained: bool | None = None):
    """Build a model. ``pretrained=False`` forces the bare architecture (no weight download)."""
    import torch

    b = _as_dict(backbone)
    if pretrained is None:
        use_imagenet = b['pretrained'] == 'imagenet'
    else:
        use_imagenet = pretrained and b['pretrained'] == 'imagenet'
    if b['source'] == 'timm':
        import timm

        model = timm.create_model(
            b['timm_name'],
            pretrained=use_imagenet,
            in_chans=b['in_channels'],
            num_classes=num_classes,
            **(b.get('timm_kwargs') or {}),
        )
    elif b['source'] == 'custom':
        module, fn = b['builder'].split(':', 1)
        model = getattr(importlib.import_module(module), fn)(b, num_classes=num_classes, pretrained=use_imagenet)
    else:
        raise ValueError(f'unknown backbone.source {b["source"]!r}')

    if b['pretrained'] not in ('imagenet', 'none') and pretrained is not False:
        state = torch.load(expand_path(b['pretrained']), map_location='cpu', weights_only=True)
        model.load_state_dict(state.get('model', state), strict=True)
    return model


def check_contract(backbone: DictConfig | dict, num_classes: int = 5, batch: int = 2) -> None:
    """Forward a zero tensor of the contract shape; fail unless the output is ``[B, num_classes]``."""
    import torch

    b = _as_dict(backbone)
    model = build_model(b, num_classes=num_classes, pretrained=False).eval()
    x = torch.zeros(batch, b['in_channels'], b['input_size'], b['input_size'])
    with torch.no_grad():
        y = model(x)
    if tuple(y.shape) != (batch, num_classes):
        raise ValueError(f'output shape {tuple(y.shape)}, expected {(batch, num_classes)}')
