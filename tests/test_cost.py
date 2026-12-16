"""cost: parameters, GMACs, inference timing and training time of the backbones of run folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from thesis_final.cli import main
from thesis_final.config import compose
from thesis_final.cost import CostError, backbone_of, count_macs, count_params, run_cost, train_time
from thesis_final.models.registry import build_model


def _write_run(root: Path, name: str, backbone: str, input_size: int, gpu: str, seconds: list[float]) -> Path:
    run = root / name
    run.mkdir(parents=True)
    b = compose(['profile=local', f'backbone={backbone}', 'backbone.pretrained=none',
                 f'backbone.input_size={input_size}']).backbone  # fmt: skip
    OmegaConf.save(OmegaConf.create({'backbone': OmegaConf.to_container(b)}), run / 'config.yaml')
    for i, s in enumerate(seconds):
        (run / f's{i}').mkdir()
        (run / f's{i}' / 'train.json').write_text(json.dumps({'seconds': s, 'resolved_epochs': 10, 'best_epoch': 3}))
    (run / 'env.json').write_text(json.dumps({'gpu': gpu, 'amp': True}))
    (run / 'results.json').write_text(json.dumps({'seeds': list(range(len(seconds)))}))
    return run


def test_count_macs_and_params_of_small_layers():
    assert count_macs(torch.nn.Linear(10, 5), (1, 10)) == 50
    conv = torch.nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=False)  # 8x8 output, 9 MACs per output value
    assert count_macs(conv, (1, 1, 8, 8)) == 4 * 8 * 8 * 9
    assert count_params(torch.nn.Linear(10, 5)) == 55


def test_resnet34_one_channel_matches_known_size():
    b = compose(['profile=local', 'backbone=resnet34']).backbone
    model = build_model(b, num_classes=5, pretrained=False)
    # torchvision ResNet-34: 21.80 M params with a 1000-class head and 3 channels, about 3.6 GMACs at 224
    assert 21.2e6 < count_params(model) < 21.4e6
    assert 3.5e9 < count_macs(model, (1, 1, 224, 224)) < 3.7e9


def test_train_time_reads_seeds_and_gpu(tmp_path):
    run = _write_run(tmp_path, 'r', 'resnet34', 32, 'GPU-A', [100.0, 200.0])
    t = train_time(run)
    assert t['gpu'] == 'GPU-A' and t['amp'] is True
    assert t['mean_seconds_per_seed'] == pytest.approx(150.0)
    assert t['mean_seconds_per_epoch'] == pytest.approx(15.0)


def test_backbone_of_requires_config(tmp_path):
    with pytest.raises(CostError):
        backbone_of(tmp_path)


def test_run_cost_writes_tables_and_ratios(tmp_path):
    base = _write_run(tmp_path, '261217000000_base', 'resnet34', 32, 'GPU-A', [100.0])
    same = _write_run(tmp_path, '261217000001_same', 'resnet34', 32, 'GPU-A', [300.0])
    other = _write_run(tmp_path, '261217000002_vit', 'vit_small', 32, 'GPU-B', [50.0])
    OmegaConf.save(  # ViT-S at 32 px needs the matching position-embedding size
        OmegaConf.create({'backbone': {**backbone_of(other), 'timm_kwargs': {'img_size': 32}}}), other / 'config.yaml'
    )
    r = run_cost(base, [same, other], device='cpu', warmup=0, iters=1, batch=2)
    out = Path(r['out_dir'])
    assert out == base / 'cost' and (out / 'cost.json').is_file()
    rows = {row['run']: row for row in r['rows']}
    assert set(rows) == {'base', 'same', 'vit'}
    assert rows['same']['params'] == rows['base']['params'] and rows['same']['gmacs'] == rows['base']['gmacs']
    assert rows['vit']['backbone'] == 'vit_small' and rows['vit']['params'] != rows['base']['params']
    md = (out / 'cost.md').read_text()
    assert '| same | 1.00x | 1.00x |' in md and '| 3.00x |' in md  # same GPU: training ratio given
    vit_ratio = next(line for line in md.splitlines() if line.startswith('| vit |') and 'x |' in line)
    assert vit_ratio.endswith('| - |')  # different GPU: no training ratio


def test_cli_cost_on_cpu_and_cuda_missing(tmp_path, monkeypatch, capsys):
    base = _write_run(tmp_path, 'base', 'resnet34', 32, 'GPU-A', [100.0])
    args = ['cost', '--base', str(base), '--device', 'cpu', '--warmup', '0', '--iters', '1', '--batch', '2']
    assert main(args) == 0
    assert 'GMACs' in capsys.readouterr().out
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert main(['cost', '--base', str(base), '--device', 'cuda']) == 2
