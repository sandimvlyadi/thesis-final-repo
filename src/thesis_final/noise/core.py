"""Stage 2 (optional): *confidence-split* sample weights.

Modes (``confidence_split.mode``):

* ``off``: every joint has weight 1.0.
* ``load``: read a CSV ``case,joint,keep,score,weight``; its MD5 is checked when ``confidence_split.md5`` is set.
  Only weights are supported: ``keep`` must be True and ``score`` must equal the original label (pruning and
  relabelling are out of scope). A copy of the CSV is stored in ``<run>/confidence_split/conf_split.csv``;
  resuming uses that copy.
* ``compute``: patient-level out-of-fold (OOF) training -> *self-confidence* -> weight ``low_weight`` for joints
  whose self-confidence is <= the ``quantile`` of their class.

The order of operations is fixed because it determines the OOF result:

1. ``seed_everything(fold_seed)`` **once** before the first fold. The global torch RNG is only drawn when a model
   is built (random head) and when the validation loader is iterated (``_base_seed`` of a loader without a
   generator), so fold k depends on the previous folds. Per-fold resume stores the torch RNG state after
   every fold.
2. Training patients are sorted, shuffled with ``np.random.default_rng(fold_seed).permutation``, and
   fold = ``index % folds``.
3. Training loader: ``Generator().manual_seed(fold_seed + fold)``, ``oof.workers`` workers **without** a
   ``worker_init_fn`` (all workers start from the same augmentation state, so the worker count is part of
   the recipe), augmentation ``A.Compose(seed=aug_seed_base + fold)``.
4. Loss ``F.cross_entropy(logit + offset, y)`` (plain mean, no sample weights), AdamW, cosine with absolute
   ``eta_min``, mixed precision on CUDA, last-epoch checkpoint. Fold predictions in fp32, softmax in float32.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

CSV_COLUMNS = ('case', 'joint', 'keep', 'score', 'weight')
STAGE_DIR = 'confidence_split'


class ConfidenceSplitError(RuntimeError):
    pass


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ weights


def confidence_weights(
    self_conf: np.ndarray, labels: np.ndarray, num_classes: int, quantile: float = 0.15, low_weight: float = 0.25
) -> np.ndarray:
    """Per class, joints with *self-confidence* <= ``np.quantile(.., quantile)`` get ``low_weight``."""
    w = np.ones(len(labels), dtype=np.float32)
    for c in range(num_classes):
        m = labels == c
        if m.any():
            q = np.quantile(self_conf[m], quantile)
            w[m & (self_conf <= q)] = low_weight
    return w


def write_conf_split(path: Path, records: list[dict], weights: np.ndarray) -> str:
    """Write the CSV (``keep=True``, ``score`` = original grade, weight as ``repr``); return its MD5."""
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(CSV_COLUMNS)
        for r, wt in zip(records, weights):
            w.writerow([r['case'], r['joint'], True, r['score'], repr(float(wt))])
    return md5_file(path)


def read_conf_split(path: Path, md5: str | None = None) -> dict[tuple[str, str], tuple[int, float]]:
    """``{(case, joint): (score, weight)}``; rejects a wrong MD5, missing columns, ``keep=False`` and duplicates."""
    if md5 is not None and (actual := md5_file(path)) != md5:
        raise ConfidenceSplitError(f'{path}: MD5 {actual}, expected {md5}')
    table: dict[tuple[str, str], tuple[int, float]] = {}
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        missing = set(CSV_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ConfidenceSplitError(f'{path}: missing columns {sorted(missing)}')
        for i, row in enumerate(reader, start=2):
            key = (row['case'], row['joint'])
            if key in table:
                raise ConfidenceSplitError(f'{path}:{i}: duplicate row {key}')
            if row['keep'] != 'True':
                raise ConfidenceSplitError(
                    f'{path}:{i}: keep={row["keep"]!r}; only weights are supported '
                    '(pruning/relabelling is out of scope)'
                )
            weight = float(row['weight'])
            if not 0.0 < weight <= 1.0:
                raise ConfidenceSplitError(f'{path}:{i}: weight={weight} is outside (0, 1]')
            table[key] = (int(row['score']), weight)
    return table


def apply_weights(
    records: list[dict], table: dict[tuple[str, str], tuple[int, float]], allow_extra: bool = False
) -> list[dict]:
    """Copies of the records with ``weight`` set from the CSV table.

    Every training joint must be in the CSV with the same grade, and the CSV must not contain other joints
    unless ``allow_extra`` (smoke-test mode ``data.limit``).
    """
    out, missing, changed = [], [], []
    for r in records:
        key = (r['case'], r['joint'])
        if key not in table:
            missing.append(key)
            continue
        score, weight = table[key]
        if score != r['score']:
            changed.append((key, r['score'], score))
        out.append(dict(r, weight=weight))
    if missing:
        raise ConfidenceSplitError(f'{len(missing)} training joints are not in the CSV, e.g. {missing[:3]}')
    if changed:
        raise ConfidenceSplitError(
            f'{len(changed)} grades in the CSV differ from the annotation (relabelling is '
            f'out of scope), e.g. {changed[:3]}'
        )
    if not allow_extra and len(table) != len(records):
        raise ConfidenceSplitError(f'CSV contains {len(table)} joints, the training split {len(records)}')
    return out


def weight_summary(records: list[dict], classes: tuple[int, ...]) -> dict[str, Any]:
    w = np.array([r.get('weight', 1.0) for r in records], dtype=np.float32)
    s = np.array([r['score'] for r in records])
    return {
        'n_joints': len(records),
        'n_low_weight': int((w < 1.0).sum()),
        'per_grade': {
            str(g): {'low': int(((s == g) & (w < 1.0)).sum()), 'full': int(((s == g) & (w == 1.0)).sum())}
            for g in classes
        },
    }


# ------------------------------------------------------------------ OOF


def assign_folds(records: list[dict], n_folds: int, seed: int) -> np.ndarray:
    """Fold per record: sorted patients -> ``default_rng(seed).permutation`` -> ``index % n_folds``."""
    patients = sorted({r['patient'] for r in records})
    if len(patients) < n_folds:
        raise ConfidenceSplitError(f'{len(patients)} training patients < {n_folds} folds')
    perm = np.random.default_rng(seed).permutation(patients)
    p_to_fold = {p: i % n_folds for i, p in enumerate(perm)}
    return np.array([p_to_fold[r['patient']] for r in records], dtype=np.int64)


def oof_optimizer_scheduler(model, cfg: DictConfig, epochs: int):
    """AdamW + cosine with absolute ``eta_min``. ``use_catalog_schedule``: apply the catalogue layer decay/warm-up."""
    import torch

    from ..train.core import build_scheduler, vit_layer_decay_groups

    o, b = cfg.confidence_split.oof, cfg.backbone
    layer_decay, warmup = (b.layer_decay, b.warmup) if o.use_catalog_schedule else (1.0, 0.0)
    params = (
        vit_layer_decay_groups(model, o.lr, o.weight_decay, layer_decay) if layer_decay < 1.0 else model.parameters()
    )
    opt = torch.optim.AdamW(params, lr=o.lr, weight_decay=o.weight_decay)
    sched = build_scheduler(
        opt,
        epochs,
        OmegaConf.create({'lr': o.lr, 'warmup': warmup, 'warmup_start_factor': cfg.train.warmup_start_factor}),
        eta_min=o.eta_min,
    )
    return opt, sched


def _rng_state() -> dict[str, Any]:
    import torch

    state = {'cpu': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict[str, Any]) -> None:
    import torch

    torch.set_rng_state(state['cpu'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def _fold_complete(stage: Path, fold: int) -> bool:
    info = stage / f'fold{fold}.json'
    return (
        info.is_file()
        and json.loads(info.read_text()).get('status') == 'complete'
        and (stage / f'fold{fold}.npz').is_file()
        and (stage / f'fold{fold}_rng.pt').is_file()
    )


def run_oof(
    cfg: DictConfig,
    records: list[dict],
    stage: Path,
    log: Callable[[str], None] = print,
    after_fold: Callable[[], None] | None = None,
) -> np.ndarray:
    """OOF softmax probabilities ``[N, classes]`` (float32) for the training ``records``; complete folds are skipped."""
    import torch
    import torch.nn.functional as F

    from ..config import load_group
    from ..data.dataset import BEDataset, make_eval_loader, make_train_loader
    from ..data.transforms import build_augment
    from ..models.registry import build_model
    from ..train.core import class_counts, logit_adjustment, resolve_epochs, seed_everything

    o, device = cfg.confidence_split.oof, cfg.profile.device
    amp = bool(cfg.profile.amp and device == 'cuda')
    classes = tuple(int(c) for c in cfg.data.classes)
    folds = assign_folds(records, o.folds, o.fold_seed)
    augment = load_group('augment', o.augment)
    stage.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    full = BEDataset.from_config(cfg, records, train=False)
    log(
        f'OOF: {len(records)} training joints loaded ({time.time() - t0:.0f} s), {o.folds} folds, '
        f'device={device}, amp={amp}'
    )
    probs = np.zeros((len(records), len(classes)), dtype=np.float32)

    seed_everything(o.fold_seed)  # once, before the first fold
    for fold in range(o.folds):
        va_idx = np.flatnonzero(folds == fold)
        tr_idx = np.flatnonzero(folds != fold)
        if _fold_complete(stage, fold):
            saved = np.load(stage / f'fold{fold}.npz')
            if not np.array_equal(saved['index'], va_idx):
                raise ConfidenceSplitError(f'{stage}/fold{fold}.npz: fold joints differ from the current data')
            probs[va_idx] = saved['probs']
            _set_rng_state(torch.load(stage / f'fold{fold}_rng.pt', weights_only=True))
            log(f'OOF fold {fold}: already complete, skipped')
            continue
        tf = time.time()
        tr_ds = full.subset(tr_idx, build_augment(augment, o.aug_seed_base + fold))
        va_ds = full.subset(va_idx, None)
        pin = device == 'cuda'
        tr_loader = make_train_loader(
            tr_ds, o.batch_size, o.fold_seed + fold, o.workers, seed_aug=False, drop_last=False, pin_memory=pin
        )
        va_loader = make_eval_loader(va_ds, o.batch_size, cfg.profile.workers, pin)
        counts = class_counts(tr_ds.labels, len(classes))
        offset = logit_adjustment(counts, o.logit_adjust_tau).to(device) if o.logit_adjust_tau > 0 else None
        model = build_model(cfg.backbone, num_classes=len(classes)).to(device)
        epochs = resolve_epochs(o.min_epochs, o.min_steps, max(1, len(tr_loader)))
        opt, sched = oof_optimizer_scheduler(model, cfg, epochs)
        scaler = torch.amp.GradScaler(torch.device(device).type, enabled=amp)
        info = {
            'fold': fold,
            'status': 'running',
            'n_train': len(tr_idx),
            'n_val': len(va_idx),
            'n_val_patients': len({records[i]['patient'] for i in va_idx}),
            'epochs': epochs,
            'train_class_counts': counts.tolist(),
        }
        (stage / f'fold{fold}.json').write_text(json.dumps(info, indent=2))

        for epoch in range(epochs):
            model.train()
            running, n_seen = 0.0, 0
            for batch in tr_loader:
                opt.zero_grad(set_to_none=True)
                img = batch['img'].to(device, non_blocking=True)
                y = batch['label'].to(device, non_blocking=True)
                with torch.autocast(device_type=torch.device(device).type, enabled=amp):
                    out = model(img)
                    loss = F.cross_entropy(out + offset[None, :] if offset is not None else out, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                running += float(loss.item()) * len(y)
                n_seen += len(y)
            sched.step()
            log(f'OOF fold {fold} ep {epoch:02d}/{epochs - 1:02d} loss={running / max(n_seen, 1):.4f}')

        model.eval()
        logits = []
        with torch.no_grad():
            for batch in va_loader:
                logits.append(model(batch['img'].to(device, non_blocking=True)).float().cpu().numpy())
        p = F.softmax(torch.from_numpy(np.concatenate(logits)), dim=1).numpy()
        probs[va_idx] = p
        np.savez_compressed(stage / f'fold{fold}.npz', probs=p, index=va_idx)
        torch.save(_rng_state(), stage / f'fold{fold}_rng.pt')
        info |= {'status': 'complete', 'seconds': round(time.time() - tf, 1)}
        (stage / f'fold{fold}.json').write_text(json.dumps(info, indent=2))
        log(f'OOF fold {fold}: done ({len(va_idx)} joints, {info["seconds"]:.0f} s)')
        del model, opt, tr_loader, va_loader, tr_ds, va_ds
        if after_fold is not None:
            after_fold()
    return probs


# ------------------------------------------------------------------ stage 2 for one run


def prepare_weights(
    cfg: DictConfig,
    run_dir: Path,
    records: list[dict],
    log: Callable[[str], None] = print,
    after_fold: Callable[[], None] | None = None,
) -> list[dict]:
    """Training records with ``weight`` according to ``confidence_split.mode``.

    Outputs are written to ``<run>/confidence_split/``.
    """
    cs = cfg.confidence_split
    classes = tuple(int(c) for c in cfg.data.classes)
    if cs.mode == 'off':
        return records
    stage = run_dir / STAGE_DIR
    csv_path, summary_path = stage / 'conf_split.csv', stage / 'confidence_split.json'
    limit = cfg.data.limit > 0

    if summary_path.is_file():  # resume: use the copy in the run folder
        summary = json.loads(summary_path.read_text())
        weighted = apply_weights(records, read_conf_split(csv_path, summary['md5']), allow_extra=limit)
        log(f'confidence-split: reusing {csv_path} (MD5 {summary["md5"]})')
        return weighted

    stage.mkdir(parents=True, exist_ok=True)
    if cs.mode == 'load':
        from ..paths import expand_path

        src = expand_path(cs.path)
        table = read_conf_split(src, cs.md5)
        weighted = apply_weights(records, table, allow_extra=limit)
        shutil.copyfile(src, csv_path)
        summary = {'mode': 'load', 'source': str(src), 'md5': md5_file(csv_path), 'md5_expected': cs.md5}
    else:
        probs = run_oof(cfg, records, stage, log, after_fold)
        labels = np.array([classes.index(r['score']) for r in records], dtype=np.int64)
        self_conf = probs[np.arange(len(labels)), labels]
        weights = confidence_weights(self_conf, labels, len(classes), cs.quantile, cs.low_weight)
        np.savez_compressed(stage / 'oof_probs.npz', probs=probs, labels=labels)
        md5 = write_conf_split(csv_path, records, weights)
        weighted = [dict(r, weight=float(w)) for r, w in zip(records, weights)]
        summary = {
            'mode': 'compute',
            'md5': md5,
            'md5_expected': cs.md5,
            'md5_match': None if cs.md5 is None else md5 == cs.md5,
            'thresholds': {
                str(g): float(np.quantile(self_conf[labels == i], cs.quantile))
                for i, g in enumerate(classes)
                if (labels == i).any()
            },
        }
    summary |= weight_summary(weighted, classes)
    summary_path.write_text(json.dumps(summary, indent=2))
    log(
        f'confidence-split ({cs.mode}): {summary["n_low_weight"]}/{len(weighted)} joints with weight < 1, '
        f'MD5 {summary["md5"]}'
    )
    return weighted
