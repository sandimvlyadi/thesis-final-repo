"""Stage 3: training per seed.

Only what the final model needs: a 5-class softmax head, cross-entropy with *logit adjustment* (offset
``tau * log(prior)`` applied inside the loss only), optional per-sample weights, AdamW, cosine schedule (plus
linear warm-up and layer-wise lr decay for ViT), mixed precision on CUDA, and checkpoint selection on a
validation metric that must improve **strictly**.

The order of operations is fixed because it determines the result:

1. ``seed_everything(seed)`` right before the model is built (timm's random head uses the global torch RNG;
   data loading and augmentation do not use that RNG).
2. The training DataLoader is built **once** (its ``manual_seed(seed)`` generator advances across epochs).
3. Every epoch: train -> ``scheduler.step()`` -> predict validation (fp32, no autocast) -> metrics with
   scikit-learn (``val_metrics``) -> save ``model_best.pt`` if the monitored metric improved.

Training never touches the test split (test logits are produced in stage 4, test metrics in stage 6).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

HISTORY_COLUMNS = (
    'epoch',
    'train_loss',
    'val_bacc4',
    'val_bacc5',
    'val_qwk',
    'val_macro_f1',
    'val_recall_ge2',
    'lr',
    'sec',
)


class TrainError(RuntimeError):
    pass


# ------------------------------------------------------------------ recipe


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch, and make cuDNN deterministic."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_epochs(epochs: int, min_steps: int, steps_per_epoch: int) -> int:
    """``max(epochs, ceil(min_steps / steps_per_epoch))``; final model: max(50, ceil(2000/397)) = 50."""
    return max(epochs, math.ceil(min_steps / max(1, steps_per_epoch)))


def class_counts(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Unweighted training class distribution (the *logit adjustment* prior)."""
    return np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.int64)


def logit_adjustment(counts: np.ndarray, tau: float = 1.0):
    """``tau * log(pi)`` with the class prior ``pi`` clipped to >= 1e-8, as float32."""
    import torch

    prior = np.asarray(counts, dtype=np.float64)
    prior = np.clip(prior / prior.sum(), 1e-8, 1.0)
    return torch.from_numpy((tau * np.log(prior)).astype(np.float32))


# ------------------------------------------------------------------ appendix heads and balancing (RUNBOOK section 12)
# The defaults (head softmax, no class weights, shuffled sampler) are the final model and take none of these paths.


def n_outputs(head: str, num_classes: int) -> int:
    """Model outputs per head: softmax K, CORN K-1, softmax + auxiliary CORN 2K-1."""
    return {'softmax': num_classes, 'corn': num_classes - 1, 'softmax_corn': 2 * num_classes - 1}[head]


def class_logits(out, head: str, num_classes: int):
    """Model output -> K class logits (what stage 4 stores and what the argmax decodes).

    ``corn``: P(Y > k) = cumulative product of the conditional sigmoids, p_c = P(Y > c-1) - P(Y > c), clipped at
    1e-7 and renormalised; the class logits are ``log p_c`` (softmax of them gives p back).
    """
    import torch

    if head == 'softmax':
        return out
    if head == 'softmax_corn':
        return out[:, :num_classes]
    if head == 'corn':
        gt = torch.cumprod(torch.sigmoid(out.float()), dim=1)
        ones, zeros = torch.ones_like(gt[:, :1]), torch.zeros_like(gt[:, :1])
        ext = torch.cat([ones, gt, zeros], dim=1)
        p = (ext[:, :-1] - ext[:, 1:]).clamp_min(1e-7)
        return torch.log(p / p.sum(dim=1, keepdim=True))
    raise ValueError(f'unknown train.head={head!r}')


def corn_logit_adjustment(counts: np.ndarray, tau: float = 1.0):
    """Conditional prior log-odds per CORN task k: ``tau * log(P(Y > k | Y >= k) / P(Y = k | Y >= k))``."""
    import torch

    counts = np.asarray(counts, dtype=np.float64)
    out = np.zeros(len(counts) - 1, dtype=np.float32)
    for k in range(len(counts) - 1):
        gt, eq = counts[k + 1 :].sum(), counts[k]
        p = np.clip(gt / max(gt + eq, 1.0), 1e-6, 1.0 - 1e-6)
        out[k] = float(tau * np.log(p / (1.0 - p)))
    return torch.from_numpy(out)


def corn_loss(logits, labels, offset=None, weights=None):
    """CORN loss (Shi et al., 2023): mean over the tasks k of the BCE of ``P(Y > k | Y >= k)`` on joints with
    ``Y >= k``; per task weighted like :func:`loss_fn`. ``offset`` = conditional logit adjustment."""
    import torch.nn.functional as F

    if offset is not None:
        logits = logits + offset[None, :]
    total, n_active = logits.new_tensor(0.0), 0
    for k in range(logits.shape[1]):
        mask = labels >= k
        if not mask.any():
            continue
        bce = F.binary_cross_entropy_with_logits(logits[mask, k].float(), (labels[mask] > k).float(), reduction='none')
        w = weights[mask] if weights is not None else None
        total = total + (bce.mean() if w is None else (bce * w).sum() / w.sum().clamp_min(1e-8))
        n_active += 1
    return total / max(n_active, 1)


def class_weight_vector(counts: np.ndarray, mode: str):
    """``inv_freq``: n / (K n_c), normalised to mean 1 (classes without joints get 0)."""
    import torch

    if mode != 'inv_freq':
        raise ValueError(f'unknown train.class_weight={mode!r}')
    c = np.asarray(counts, dtype=np.float64)
    w = np.where(c > 0, c.sum() / (len(c) * np.maximum(c, 1.0)), 0.0)
    return torch.from_numpy((w / w[c > 0].mean()).astype(np.float32))


def balanced_sample_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Sampler weight of every training joint: 1 / n_c of its class."""
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    return 1.0 / counts[labels]


def head_loss(out, labels, w, head: str, num_classes: int, offset=None, corn_offset=None, corn_weight: float = 0.5):
    """Loss of the appendix heads; ``softmax`` is :func:`loss_fn` itself."""
    if head == 'softmax':
        return loss_fn(out, labels, offset, w)
    if head == 'corn':
        return corn_loss(out, labels, corn_offset, w)
    if head == 'softmax_corn':
        return loss_fn(out[:, :num_classes], labels, offset, w) + corn_weight * corn_loss(
            out[:, num_classes:], labels, corn_offset, w
        )
    raise ValueError(f'unknown train.head={head!r}')


def loss_fn(logits, labels, offset=None, weights=None):
    """Cross-entropy on ``logit + offset``.

    With sample weights: ``sum(l_i * w_i) / sum(w_i)``; without: the plain mean. Training always passes the
    weights (all 1.0 when confidence-split is off) because in floating point the weighted formula can differ by
    one ULP from ``mean()``, and the recipe is defined with the weighted formula.
    """
    import torch.nn.functional as F

    adj = logits + offset[None, :] if offset is not None else logits
    loss = F.cross_entropy(adj, labels, reduction='none')
    if weights is None:
        return loss.mean()
    return (loss * weights).sum() / weights.sum().clamp_min(1e-8)


def vit_layer_decay_groups(model, base_lr: float, weight_decay: float, decay: float) -> list[dict]:
    """Layer-wise lr decay for ViT: lr per block, no weight decay for biases, norms and tokens."""
    if not hasattr(model, 'blocks'):
        raise TrainError(f'train.layer_decay < 1 requires a ViT with .blocks, not {type(model).__name__}')
    n_layers = len(model.blocks) + 2

    def layer_id(name: str) -> int:
        if name in ('cls_token', 'pos_embed') or name.startswith('patch_embed'):
            return 0
        if name.startswith('blocks.'):
            return int(name.split('.')[1]) + 1
        return n_layers - 1

    groups: dict[tuple[int, bool], list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lid = layer_id(name)
        no_wd = p.ndim <= 1 or name in ('cls_token', 'pos_embed')
        groups.setdefault((lid, no_wd), []).append(p)
    return [
        {
            'params': params,
            'lr': base_lr * (decay ** (n_layers - 1 - lid)),
            'weight_decay': 0.0 if no_wd else weight_decay,
        }
        for (lid, no_wd), params in sorted(groups.items())
    ]


def build_optimizer(model, t: DictConfig):
    import torch

    params = (
        vit_layer_decay_groups(model, t.lr, t.weight_decay, t.layer_decay)
        if t.layer_decay < 1.0
        else list(model.parameters())
    )
    return torch.optim.AdamW(params, lr=t.lr, weight_decay=t.weight_decay)


def build_scheduler(optimizer, epochs: int, t: DictConfig, eta_min: float | None = None):
    """Stepped per epoch. Without warm-up: cosine with ``T_max=epochs``; with warm-up: LinearLR, then cosine.

    ``eta_min`` defaults to ``lr * eta_min_factor`` (stage 3); the stage-2 OOF models pass an absolute value.
    """
    import torch

    if eta_min is None:
        eta_min = t.lr * t.eta_min_factor
    warmup_epochs = round(epochs * t.warmup)
    if warmup_epochs <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
    warm = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=t.warmup_start_factor, end_factor=1.0, total_iters=warmup_epochs
    )
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=eta_min)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cos], milestones=[warmup_epochs])


# ------------------------------------------------------------------ validation metrics (checkpoint selection)


def val_metrics(gt_scores: np.ndarray, pred_scores: np.ndarray, classes: tuple[int, ...]) -> dict[str, Any]:
    """Validation metrics computed with scikit-learn; used for ``history.csv`` and checkpoint selection.

    Deliberately separate from ``evaluate.metrics`` (the pure-Python arithmetic of ``results.json``): the two
    agree up to floating-point rounding, and checkpoint selection is defined with this implementation.
    """
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

    y_true = np.asarray(gt_scores, dtype=np.int64)
    y_pred = np.asarray(pred_scores, dtype=np.int64)
    to_idx = {s: i for i, s in enumerate(classes)}
    t_pos = np.array([to_idx[int(s)] for s in y_true], dtype=np.int64)
    p_pos = np.array([to_idx[int(s)] for s in y_pred], dtype=np.int64)
    t4, p4 = np.minimum(y_true, 3), np.minimum(y_pred, 3)
    labels = list(range(len(classes)))
    ge2 = y_true >= 2
    return {
        'n_joints': len(y_true),
        'bacc4': float(balanced_accuracy_score(t4, p4)),
        'bacc5': float(balanced_accuracy_score(t_pos, p_pos)),
        'qwk': float(cohen_kappa_score(t_pos, p_pos, weights='quadratic', labels=labels)),
        'qwk4': float(cohen_kappa_score(t4, p4, weights='quadratic', labels=[0, 1, 2, 3])),
        'macro_f1': float(f1_score(t_pos, p_pos, average='macro', labels=labels, zero_division=0)),
        'mae': float(np.mean(np.abs(y_true - y_pred))),
        'recall_ge2': float(np.mean(y_pred[ge2] >= 2)) if ge2.any() else float('nan'),
    }


def predict_val(
    model, loader, device: str, classes: tuple[int, ...], head: str = 'softmax'
) -> tuple[np.ndarray, np.ndarray]:
    """``(gt, pred)`` on the SvdH scale (argmax of the class logits). fp32, without autocast."""
    import torch

    classes_arr = np.asarray(classes, dtype=np.int64)
    model.eval()
    gt, pred = [], []
    with torch.no_grad():
        for batch in loader:
            out = class_logits(model(batch['img'].to(device, non_blocking=True)), head, len(classes))
            pred.append(classes_arr[out.argmax(dim=1).cpu().numpy()])
            gt.append(batch['score'].numpy())
    return np.concatenate(gt), np.concatenate(pred)


# ------------------------------------------------------------------ one seed


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_complete(out_dir: Path) -> bool:
    """A seed is complete when ``train.json`` says so and its checkpoint is intact."""
    info_path, ckpt = out_dir / 'train.json', out_dir / 'model_best.pt'
    if not (info_path.is_file() and ckpt.is_file()):
        return False
    info = json.loads(info_path.read_text())
    return info.get('status') == 'complete' and info.get('checkpoint_sha256') == _sha256(ckpt)


def train_seed(
    cfg: DictConfig, seed: int, out_dir: Path, train_ds, val_ds, log: Callable[[str], None] = print
) -> dict[str, Any]:
    """Train one seed; write ``model_best.pt``, ``history.csv`` and ``train.json`` to ``out_dir``.

    ``train_ds.transform`` is replaced by this seed's augmentation; the image cache is reused.
    """
    import torch

    from ..data.dataset import make_eval_loader, make_train_loader
    from ..data.transforms import build_augment
    from ..models.registry import build_model

    t, device = cfg.train, cfg.profile.device
    amp = bool(cfg.profile.amp and device == 'cuda')
    classes = tuple(int(c) for c in cfg.data.classes)
    num_classes = len(classes)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in ('model_best.pt', 'history.csv', 'train.json'):  # incomplete seed: start over
        (out_dir / stale).unlink(missing_ok=True)

    seed_everything(seed)
    train_ds.transform = build_augment(cfg.augment, seed if t.seed_aug else None)
    pin = device == 'cuda'
    head = t.head
    sampler_w = balanced_sample_weights(train_ds.labels, num_classes) if t.sampler == 'balanced' else None
    train_loader = make_train_loader(
        train_ds, t.batch_size, seed, t.workers, t.seed_aug, t.drop_last, pin, sample_weights=sampler_w
    )
    val_loader = make_eval_loader(val_ds, t.batch_size, cfg.profile.workers, pin)
    steps_per_epoch = max(1, len(train_loader))
    epochs = resolve_epochs(t.epochs, t.min_steps, steps_per_epoch)
    counts = class_counts(train_ds.labels, num_classes)
    weighted = bool((train_ds.weights != 1.0).any())

    model = build_model(cfg.backbone, num_classes=n_outputs(head, num_classes)).to(device)
    offset = logit_adjustment(counts, t.logit_adjust_tau).to(device) if t.logit_adjust_tau > 0 else None
    corn_offset = (
        corn_logit_adjustment(counts, t.logit_adjust_tau).to(device)
        if head != 'softmax' and t.logit_adjust_tau > 0
        else None
    )
    cls_w = class_weight_vector(counts, t.class_weight).to(device) if t.class_weight != 'none' else None
    optimizer = build_optimizer(model, t)
    scheduler = build_scheduler(optimizer, epochs, t)
    scaler = torch.amp.GradScaler(torch.device(device).type, enabled=amp)

    meta = {
        'seed': seed,
        'resolved_epochs': epochs,
        'steps_per_epoch': steps_per_epoch,
        'n_train_joints': len(train_ds),
        'n_train_patients': len({r['patient'] for r in train_ds.records}),
        'n_val_joints': len(val_ds),
        'classes': list(classes),
        'train_class_counts': counts.tolist(),
        'weighted_samples': weighted,
        'n_low_weight': int((train_ds.weights < 1.0).sum()),
        'confidence_split': cfg.confidence_split.mode,
        'device': device,
        'amp': amp,
        'config': OmegaConf.to_container(cfg, resolve=True),
    }
    info = {k: v for k, v in meta.items() if k != 'config'} | {'status': 'running'}
    (out_dir / 'train.json').write_text(json.dumps(info, indent=2))
    log(
        f's{seed}: {len(train_ds)} training joints, {steps_per_epoch} steps/epoch, {epochs} epochs, '
        f'device={device}, amp={amp}'
    )

    ckpt_path = out_dir / 'model_best.pt'
    best_score, best_epoch, best_val = -math.inf, -1, None
    history: list[dict[str, Any]] = []
    t_start = time.time()
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        running, n_seen = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            img = batch['img'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            w = batch['weight'].to(device, non_blocking=True)  # always weighted (all 1.0 when off)
            if cls_w is not None:
                w = w * cls_w[labels]
            with torch.autocast(device_type=torch.device(device).type, enabled=amp):
                if head == 'softmax':
                    loss = loss_fn(model(img), labels, offset, w)
                else:
                    loss = head_loss(model(img), labels, w, head, num_classes, offset, corn_offset, t.corn_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            bs = len(batch['label'])
            running += float(loss.item()) * bs
            n_seen += bs
        scheduler.step()

        gt, pred = predict_val(model, val_loader, device, classes, head)
        vm = val_metrics(gt, pred, classes)
        dt = time.time() - t0
        history.append(
            {
                'epoch': epoch,
                'train_loss': running / max(n_seen, 1),
                'val_bacc4': vm['bacc4'],
                'val_bacc5': vm['bacc5'],
                'val_qwk': vm['qwk'],
                'val_macro_f1': vm['macro_f1'],
                'val_recall_ge2': vm['recall_ge2'],
                'lr': optimizer.param_groups[-1]['lr'],
                'sec': dt,
            }
        )
        score = vm[t.monitor]
        if score > best_score:  # strictly greater
            best_score, best_epoch, best_val = score, epoch, vm
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'val': vm, 'args': meta}, ckpt_path)
        log(
            f's{seed} ep {epoch:02d}/{epochs - 1:02d} loss={history[-1]["train_loss"]:.4f} '
            f'val_bacc4={vm["bacc4"]:.4f} val_qwk={vm["qwk"]:.4f} ({dt:.1f}s)' + (' *' if epoch == best_epoch else '')
        )
        _write_history(out_dir / 'history.csv', history)  # every epoch: readable if the run is interrupted

    info |= {
        'status': 'complete',
        'best_epoch': best_epoch,
        'monitor': t.monitor,
        'best_val': best_val,
        'checkpoint_sha256': _sha256(ckpt_path),
        'seconds': round(time.time() - t_start, 1),
    }
    (out_dir / 'train.json').write_text(json.dumps(info, indent=2))
    log(f's{seed}: best epoch {best_epoch}, val {t.monitor}={best_score:.4f}')
    return info


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    """``history.csv`` with floats written as ``repr`` (full precision)."""
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(HISTORY_COLUMNS)
        for r in rows:
            w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in HISTORY_COLUMNS])


# ------------------------------------------------------------------ all seeds


def load_train_val(
    cfg: DictConfig,
    run_dir: Path | None = None,
    log: Callable[[str], None] = print,
    after_fold: Callable[[], None] | None = None,
) -> tuple[Any, Any]:
    """Training (augmentation is attached per seed) and validation datasets; checks counts and patient leakage.

    Sample weights come from stage 2 (``confidence_split.mode`` other than ``off``; requires ``run_dir``).
    """
    from ..data.dataset import BEDataset, load_split
    from ..noise.core import prepare_weights

    records = {s: load_split(cfg, s) for s in ('train', 'val')}
    for split, rec in records.items():
        expected = cfg.data.expected_counts.get(split)
        if cfg.data.limit == 0 and expected is not None and len(rec) != expected:
            raise TrainError(f'split {split}: {len(rec)} joints, expected {expected}')
    leak = {r['patient'] for r in records['train']} & {r['patient'] for r in records['val']}
    if leak:
        raise TrainError(f'patients leak between train and val: {sorted(leak)[:5]}')
    if cfg.confidence_split.mode != 'off':
        if run_dir is None:
            raise TrainError('confidence_split.mode other than "off" requires a run folder')
        records['train'] = prepare_weights(cfg, run_dir, records['train'], log, after_fold)
    train_ds = BEDataset.from_config(cfg, records['train'], train=True, seed=None)
    val_ds = BEDataset.from_config(cfg, records['val'], train=False)
    return train_ds, val_ds


def run_train(cfg: DictConfig, run_dir: Path, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Stage 3 for all ``run.seeds`` in ``run_dir/s<seed>/``; complete seeds are skipped."""
    from ..runs import seed_dir
    from ..sync import push_run

    todo = [s for s in cfg.run.seeds if not seed_complete(seed_dir(run_dir, s))]
    done = {
        f's{s}': json.loads((seed_dir(run_dir, s) / 'train.json').read_text()) for s in cfg.run.seeds if s not in todo
    }
    for key in done:
        log(f'{key}: training already complete, skipped')
    if not todo:
        return done
    t0 = time.time()
    train_ds, val_ds = load_train_val(cfg, run_dir, log, after_fold=lambda: push_run(cfg, run_dir, log))
    log(f'data loaded: train {len(train_ds)}, val {len(val_ds)} ({time.time() - t0:.0f} s)')
    for seed in todo:
        done[f's{seed}'] = train_seed(cfg, seed, seed_dir(run_dir, seed), train_ds, val_ds, log)
        push_run(cfg, run_dir, log)  # after every seed: an interrupted cloud session loses nothing
    return {f's{s}': done[f's{s}'] for s in cfg.run.seeds}
