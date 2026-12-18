"""Stage 1: the BE dataset and data loaders.

Behaviour that determines the results (and is therefore fixed):

* ``limit > 0`` takes the **first** N records of each split.
* Images are preloaded once (uint8, already resized); augmentation is applied in every ``__getitem__``.
* Augmentation seed: ``A.Compose(seed=seed)``; with ``workers > 0`` every worker calls
  ``transform.set_random_seed(seed + worker_id)`` when it is created. Because a DataLoader creates fresh
  workers every epoch, each worker's augmentation stream repeats every epoch; it is the sample order (from a
  generator that keeps advancing) that pairs images with different augmentations across epochs.
* Batches are distributed to workers round-robin, so **the number of training workers determines which
  augmentation each sample receives**. ``train.workers`` is therefore part of the recipe, not of the profile.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from ..paths import expand_path
from .records import load_records
from .transforms import build_augment, read_roi, to_tensor


def load_split(cfg: DictConfig, split: str, root: str | Path | None = None) -> list[dict]:
    """Records of one split according to the configuration (including ``data.limit``)."""
    records = load_records(
        expand_path(root or cfg.profile.data_root),
        split,
        list(cfg.data.joints),
        cfg.data.annotation_file,
        cfg.data.score_key_prefix,
        tuple(cfg.data.image_exts),
    )
    if not records:
        raise RuntimeError(f'No BE records in split {split!r} ({root or cfg.profile.data_root})')
    return records[: cfg.data.limit] if cfg.data.limit > 0 else records


class BEDataset(Dataset):
    """One item = one (hand, joint). ``label`` = class index 0..4 of the SvdH grade (-1 when unlabelled)."""

    def __init__(
        self,
        records: list[dict],
        classes: tuple[int, ...] = (0, 1, 2, 3, 5),
        input_size: int = 224,
        in_channels: int = 1,
        normalize: str = 'none',
        resize_mode: str = 'stretch',
        transform=None,
        preload: bool = True,
        resize_impl: str = 'x86',
    ):
        self.records = records
        self.classes = tuple(classes)
        score_to_class = {s: i for i, s in enumerate(self.classes)}
        missing = {r['score'] for r in records if r['score'] is not None} - set(self.classes)
        if missing:
            raise ValueError(f'Grades {sorted(missing)} are not in classes {self.classes}')
        # score None = new image without a label (predict command): label and score are -1
        self.labels = np.array(
            [score_to_class[r['score']] if r['score'] is not None else -1 for r in records], dtype=np.int64
        )
        self.weights = np.array([float(r.get('weight', 1.0)) for r in records], dtype=np.float32)
        self.input_size, self.in_channels, self.normalize = input_size, in_channels, normalize
        self.resize_mode, self.resize_impl = resize_mode, resize_impl
        self.transform = transform
        self.cache = (
            np.stack([read_roi(r['img_path'], input_size, resize_mode, resize_impl) for r in records])
            if preload and records
            else None
        )

    @classmethod
    def from_config(cls, cfg: DictConfig, records: list[dict], train: bool, seed: int | None = None) -> BEDataset:
        """Augmentation only for training; the augmentation seed is ``seed`` when ``train.seed_aug``."""
        transform = build_augment(cfg.augment, seed if cfg.train.seed_aug else None) if train else None
        b = cfg.backbone
        return cls(
            records,
            tuple(cfg.data.classes),
            b.input_size,
            b.in_channels,
            b.normalize,
            cfg.preprocess.resize_mode,
            transform,
            cfg.data.preload,
            cfg.preprocess.resize_impl,
        )

    def subset(self, indices, transform=None) -> BEDataset:
        """A subset of records (in ``indices`` order) sharing the image cache; used for the stage-2 OOF folds."""
        idx = np.asarray(indices, dtype=np.int64)
        sub = object.__new__(BEDataset)
        sub.__dict__.update(self.__dict__)
        sub.records = [self.records[i] for i in idx]
        sub.labels, sub.weights = self.labels[idx], self.weights[idx]
        sub.cache = self.cache[idx] if self.cache is not None else None
        sub.transform = transform
        return sub

    def __len__(self) -> int:
        return len(self.records)

    def image(self, idx: int) -> np.ndarray:
        """uint8 ROI after resizing, before augmentation."""
        if self.cache is not None:
            return self.cache[idx]
        return read_roi(self.records[idx]['img_path'], self.input_size, self.resize_mode, self.resize_impl)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        img = self.image(idx)
        if self.transform is not None:
            img = self.transform(image=img)['image']
        return {
            'img': to_tensor(img, self.in_channels, self.normalize),
            'label': torch.tensor(int(self.labels[idx]), dtype=torch.long),
            'score': torch.tensor(rec['score'] if rec['score'] is not None else -1, dtype=torch.long),
            'weight': torch.tensor(self.weights[idx], dtype=torch.float32),
            'case': rec['case'],
            'joint': rec['joint'],
            'patient': rec['patient'],
        }


def seed_augmentation_worker(seed: int, worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: reseed the worker's copy of the augmentation pipeline."""
    ds = torch.utils.data.get_worker_info().dataset
    transform = getattr(ds, 'transform', None)
    if transform is None and hasattr(ds, 'dataset'):
        transform = getattr(ds.dataset, 'transform', None)
    if transform is not None:
        transform.set_random_seed(seed + worker_id)


def make_train_loader(
    ds: Dataset,
    batch_size: int,
    seed: int,
    workers: int,
    seed_aug: bool = True,
    drop_last: bool = False,
    pin_memory: bool = False,
    sample_weights=None,
) -> DataLoader:
    """Training loader. **Build it once per run and reuse it every epoch.**

    ``sample_weights`` (appendix arm D2, RUNBOOK section 12): sampling with replacement, ``len(ds)`` draws per
    epoch, from the same once-seeded generator. ``None`` (the final model) = a shuffled pass over the data.

    The shuffling generator is seeded once with ``seed`` and keeps advancing, so the permutation of epoch ``e``
    is the ``e``-th draw from that generator. Rebuilding the loader every epoch (e.g. with ``seed + epoch``)
    gives a different sample order and therefore different results.
    """
    worker_init = partial(seed_augmentation_worker, seed) if (seed_aug and workers > 0) else None
    gen = torch.Generator().manual_seed(seed)
    if sample_weights is not None:
        from torch.utils.data import WeightedRandomSampler

        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double), len(ds), replacement=True, generator=gen
        )
        return DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            worker_init_fn=worker_init,
        )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        worker_init_fn=worker_init,
    )


def make_eval_loader(ds: Dataset, batch_size: int, workers: int, pin_memory: bool = False) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin_memory)
