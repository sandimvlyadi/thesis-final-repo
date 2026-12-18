"""Stage 4: inference, checkpoint -> raw validation/test logits.

``model.eval()``, ``torch.no_grad()``, **fp32 without autocast** (mixed precision is only used for training),
an unshuffled loader, one forward pass per joint, and raw logits WITHOUT the logit-adjustment offset.

Logits computed on different hardware are not guaranteed to be bit-identical (CPU vs GPU, TF32 in cuDNN on
Ampere/Ada GPUs); such differences are expected and are not treated as errors.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig

from ..logits import LogitsError, save_logits, sha256_file

SPLITS = ('val', 'test')


def load_checkpoint(path: Path, backbone: DictConfig, num_classes: int, head: str = 'softmax'):
    """Model from the backbone catalogue (no ImageNet download) + ``state['model']`` (strict)."""
    import torch

    from ..models.registry import build_model
    from ..train.core import n_outputs

    state = torch.load(path, map_location='cpu', weights_only=True)
    model = build_model(backbone, num_classes=n_outputs(head, num_classes), pretrained=False)
    model.load_state_dict(state.get('model', state), strict=True)
    meta = {'epoch': state.get('epoch'), 'val': state.get('val')} if isinstance(state, dict) else {}
    return model.eval(), meta


def predict_logits(model, loader, device: str, head: str = 'softmax', num_classes: int = 5) -> dict[str, Any]:
    """Class logits per joint (``train.core.class_logits``: the raw outputs for the softmax head)."""
    import torch

    from ..train.core import class_logits

    model = model.to(device).eval()
    logits, labels, gt, case, patient, joint = [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            out = class_logits(model(batch['img'].to(device, non_blocking=True)), head, num_classes)
            logits.append(out.float().cpu().numpy())
            labels.append(batch['label'].numpy())
            gt.append(batch['score'].numpy())
            case += list(batch['case'])
            patient += list(batch['patient'])
            joint += list(batch['joint'])
    return {
        'logits': np.concatenate(logits).astype(np.float32),
        'labels': np.concatenate(labels).astype(np.int64),
        'gt': np.concatenate(gt).astype(np.int64),
        'case': case,
        'patient': patient,
        'joint': joint,
    }


def infer_seed(cfg: DictConfig, ckpt: Path, out_dir: Path, datasets: dict[str, Any], log=print) -> dict[str, Any]:
    """Write ``{val,test}_logits.npz`` and ``infer.json`` for one checkpoint.

    Skipped when ``infer.json`` records the same checkpoint SHA-256 and the logit files are intact.
    """
    from ..data.dataset import make_eval_loader

    classes = np.asarray(cfg.data.classes, dtype=np.int64)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sha = sha256_file(ckpt)
    info_path = out_dir / 'infer.json'
    if info_path.is_file():
        info = json.loads(info_path.read_text())
        if info.get('checkpoint_sha256') == ckpt_sha and all(
            (out_dir / f'{s}_logits.npz').is_file()
            and sha256_file(out_dir / f'{s}_logits.npz') == info['splits'][s]['sha256']
            for s in SPLITS
        ):
            log(f'{out_dir.name}: logits for this checkpoint already exist, skipped')
            return info

    head = cfg.train.head
    model, meta = load_checkpoint(ckpt, cfg.backbone, len(classes), head)
    info: dict[str, Any] = {
        'checkpoint': str(ckpt),
        'checkpoint_sha256': ckpt_sha,
        'checkpoint_epoch': meta.get('epoch'),
        'device': cfg.profile.device,
        'batch_size': cfg.infer.batch_size,
        'splits': {},
    }
    for split in SPLITS:
        t0 = time.time()
        loader = make_eval_loader(
            datasets[split], cfg.infer.batch_size, cfg.profile.workers, pin_memory=cfg.profile.device == 'cuda'
        )
        r = predict_logits(model, loader, cfg.profile.device, head, len(classes))
        path = out_dir / f'{split}_logits.npz'
        save_logits(
            path, r['logits'], r['labels'], r['gt'], classes[r['logits'].argmax(1)], r['case'], r['patient'], r['joint']
        )
        info['splits'][split] = {
            'n': len(r['labels']),
            'sha256': sha256_file(path),
            'seconds': round(time.time() - t0, 1),
        }
        log(f'{out_dir.name}: {split} {len(r["labels"])} joints, {time.time() - t0:.0f} s')
    info_path.write_text(json.dumps(info, indent=2))
    return info


def find_checkpoint(ckpt_dir: Path, seed: int) -> Path:
    path = ckpt_dir / f's{seed}' / 'model_best.pt'
    if not path.is_file():
        raise LogitsError(f'Checkpoint for seed {seed} does not exist: {path}')
    return path


def run_infer(cfg: DictConfig, ckpt_dir: Path, run_dir: Path, log=print) -> dict:
    """Stage 4 for all ``run.seeds``: checkpoints ``<ckpt_dir>/s<seed>/model_best.pt``."""
    from ..data.dataset import BEDataset, load_split

    ckpts = {seed: find_checkpoint(ckpt_dir, seed) for seed in cfg.run.seeds}  # fail fast
    datasets = {}
    for split in SPLITS:
        records = load_split(cfg, split)
        expected = cfg.data.expected_counts.get(split)
        if cfg.data.limit == 0 and expected is not None and len(records) != expected:
            raise LogitsError(f'split {split}: {len(records)} joints, expected {expected}')
        datasets[split] = BEDataset.from_config(cfg, records, train=False)
    return {f's{seed}': infer_seed(cfg, ckpt, run_dir / f's{seed}', datasets, log) for seed, ckpt in ckpts.items()}
