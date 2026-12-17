"""Compute cost of the backbones of evaluated run folders, for the appendix.

Per run folder (its ``config.yaml`` names the backbone):

* parameters (all, trainable or not) of the model with its 5-logit head;
* GMACs of one forward pass of one joint ``[1, in_channels, input_size, input_size]``, counted by
  ``torch.utils.flop_counter.FlopCounterMode`` (FLOPs / 2; one multiply-add = 2 FLOPs);
* fp32 inference time on one device, the same for every run of one call: batch-1 latency and batch-32
  time per joint (median over ``iters`` timed passes after ``warmup`` passes, random weights: the
  architecture alone sets the time). Stage 4 also runs fp32 without autocast;
* training time per seed from ``s<seed>/train.json`` (``seconds``; the hardware is in ``env.json``).

Results: ``<out>/cost.json`` and ``<out>/cost.md`` (default ``<base>/cost``).
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from .compare.core import run_label
from .models.registry import build_model


class CostError(RuntimeError):
    """A run folder cannot be measured."""


def backbone_of(run_dir: Path) -> dict:
    path = run_dir / 'config.yaml'
    if not path.is_file():
        raise CostError(f'{run_dir}: no config.yaml')
    cfg = OmegaConf.load(path)
    if 'backbone' not in cfg:
        raise CostError(f'{path}: no backbone section')
    return OmegaConf.to_container(cfg.backbone, resolve=True)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model, shape: tuple[int, ...]) -> int:
    """Multiply-accumulate operations of one forward pass of a zero tensor of ``shape``."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    model = model.eval()
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(torch.zeros(shape))
    return counter.get_total_flops() // 2


def time_inference(model, shape: tuple[int, ...], device: str, warmup: int = 10, iters: int = 50) -> float:
    """Median wall time of one fp32 forward pass (seconds), synchronised on CUDA."""
    import torch

    if iters < 1:
        raise CostError('iters must be >= 1')
    model = model.eval().to(device)
    x = torch.randn(shape, device=device)
    cuda = device.startswith('cuda')
    times = []
    with torch.no_grad():
        for i in range(warmup + iters):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            if i >= warmup:
                times.append(time.perf_counter() - t0)
    return statistics.median(times)


def train_time(run_dir: Path) -> dict[str, Any]:
    """Training time per seed from ``s<seed>/train.json`` and the GPU from ``env.json``."""
    seeds = {}
    for f in sorted(run_dir.glob('s*/train.json')):
        t = json.loads(f.read_text())
        if 'seconds' not in t:
            continue
        seeds[f.parent.name] = {
            'seconds': float(t['seconds']),
            'epochs': t.get('resolved_epochs'),
            'best_epoch': t.get('best_epoch'),
        }
    env_path = run_dir / 'env.json'
    env = json.loads(env_path.read_text()) if env_path.is_file() else {}
    secs = [s['seconds'] for s in seeds.values()]
    epochs = [s['epochs'] for s in seeds.values() if s['epochs']]
    return {
        'gpu': env.get('gpu'),
        'amp': env.get('amp'),
        'seeds': seeds,
        'mean_seconds_per_seed': statistics.mean(secs) if secs else None,
        'mean_seconds_per_epoch': (sum(secs) / sum(epochs)) if secs and len(epochs) == len(secs) else None,
    }


def run_cost(
    base_dir: Path,
    other_dirs: list[Path],
    out_dir: Path | None = None,
    device: str = 'cuda',
    warmup: int = 10,
    iters: int = 50,
    batch: int = 32,
) -> dict[str, Any]:
    """Measure the backbone of ``base_dir`` and of every folder in ``other_dirs``; write cost.json/.md."""
    import torch

    from .env import collect_env

    if device.startswith('cuda') and not torch.cuda.is_available():
        raise CostError('device cuda requested, but CUDA is not available (use --device cpu)')
    if batch < 1:
        raise CostError('batch must be >= 1')
    rows = []
    measured: dict[str, dict] = {}  # one measurement per backbone, shared by the runs that use it
    for d in [base_dir, *other_dirs]:
        b = backbone_of(d)
        key = json.dumps({k: b.get(k) for k in ('source', 'timm_name', 'builder', 'input_size', 'in_channels',
                                                  'timm_kwargs')}, sort_keys=True)  # fmt: skip
        if key not in measured:
            one = (1, b['in_channels'], b['input_size'], b['input_size'])
            model = build_model(b, num_classes=5, pretrained=False)
            measured[key] = {
                'params': count_params(model),
                'macs': count_macs(model, one),
                'latency_ms': 1000 * time_inference(model, one, device, warmup, iters),
                'batch_ms_per_joint': 1000 * time_inference(model, (batch, *one[1:]), device, warmup, iters) / batch,
            }
            del model
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
        m = measured[key]
        rows.append(
            {
                'run': run_label(d),
                'dir': str(d),
                'backbone': b['name'],
                'timm_name': b.get('timm_name'),
                'input': [b['in_channels'], b['input_size'], b['input_size']],
                'params': m['params'],
                'gmacs': m['macs'] / 1e9,
                'latency_ms': m['latency_ms'],
                'batch_ms_per_joint': m['batch_ms_per_joint'],
                'train': train_time(d),
            }
        )
    env = collect_env()
    result: dict[str, Any] = {
        'device': device,
        'gpu': env.get('gpu') if device.startswith('cuda') else env.get('machine'),
        'torch': env.get('torch'),
        'precision': 'fp32',
        'batch': batch,
        'warmup': warmup,
        'iters': iters,
        'rows': rows,
    }
    out = out_dir or base_dir / 'cost'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'cost.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'cost.md').write_text(render_markdown(result))
    result['out_dir'] = str(out)
    return result


def _fmt(x: float | None, nd: int) -> str:
    return '-' if x is None else f'{x:.{nd}f}'


def render_markdown(r: dict[str, Any]) -> str:
    base = r['rows'][0]
    lines = [
        f'# Compute cost: {base["run"]}',
        '',
        f'Inference: {r["precision"]}, device `{r["device"]}` ({r["gpu"]}), torch {r["torch"]}; median of '
        f'{r["iters"]} timed passes after {r["warmup"]} warm-up passes; random weights (the architecture sets the '
        'time). GMACs: one joint, one forward pass (FLOPs / 2). Training: mean wall time per seed from each run '
        "folder, on that run's own hardware (AMP as recorded in `env.json`).",
        '',
        f'| Run | Backbone | Params (M) | GMACs | Latency, batch 1 (ms) | Batch {r["batch"]} (ms/joint) '
        '| Train GPU | Train min/seed | Train s/epoch |',
        '|---|---|---:|---:|---:|---:|---|---:|---:|',
    ]
    for row in r['rows']:
        t = row['train']
        mins = None if t['mean_seconds_per_seed'] is None else t['mean_seconds_per_seed'] / 60
        lines.append(
            f'| {row["run"]} | {row["backbone"]} | {row["params"] / 1e6:.2f} | {row["gmacs"]:.3f} | '
            f'{row["latency_ms"]:.2f} | {row["batch_ms_per_joint"]:.3f} | {t["gpu"] or "-"} | {_fmt(mins, 1)} | '
            f'{_fmt(t["mean_seconds_per_epoch"], 1)} |'
        )
    lines += [
        '',
        f'Ratio to the base run ({base["backbone"]}); training time only between runs on the same GPU:',
        '',
        '| Run | Params | GMACs | Latency, batch 1 | Batch, per joint | Train time/seed |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    bt, bgpu = base['train']['mean_seconds_per_seed'], base['train']['gpu']
    for row in r['rows']:
        t = row['train']['mean_seconds_per_seed']
        tr = f'{t / bt:.2f}x' if t and bt and row['train']['gpu'] == bgpu else '-'
        lines.append(
            f'| {row["run"]} | {row["params"] / base["params"]:.2f}x | {row["gmacs"] / base["gmacs"]:.2f}x | '
            f'{row["latency_ms"] / base["latency_ms"]:.2f}x | '
            f'{row["batch_ms_per_joint"] / base["batch_ms_per_joint"]:.2f}x | {tr} |'
        )
    lines.append('')
    return '\n'.join(lines)
