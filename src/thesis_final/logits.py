"""Per-split logit files (output of stage 4, input of stages 5-6).

``{split}_logits.npz`` holds ``logits`` float32 [N, 5], ``labels`` int64 (class index 0..4), ``gt`` int64
(SvdH grade), ``pred`` int64 (SvdH grade of the argmax) and ``case``/``patient``/``joint`` strings.

Logits are read as Python ``float`` (an exact float32 -> float64 conversion), and stages 5-6 are written in
plain Python with a fixed summation order, so their results do not depend on BLAS or vectorisation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KEYS = ('logits', 'labels', 'gt', 'pred', 'case', 'patient', 'joint')


class LogitsError(ValueError):
    """A logit file is incomplete or inconsistent."""


@dataclass(frozen=True)
class LogitSet:
    logits: list[list[float]]
    labels: list[int]
    gt: list[int]
    case: list[str]
    patient: list[str]
    joint: list[str]
    path: str
    sha256: str

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, idx: list[int]) -> LogitSet:
        def pick(xs: list) -> list:
            return [xs[i] for i in idx]

        return LogitSet(
            pick(self.logits),
            pick(self.labels),
            pick(self.gt),
            pick(self.case),
            pick(self.patient),
            pick(self.joint),
            self.path,
            self.sha256,
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_logits(path: str | Path, classes: list[int] | tuple[int, ...] = (0, 1, 2, 3, 5)) -> LogitSet:
    path = Path(path)
    if not path.is_file():
        raise LogitsError(f'Logit file does not exist: {path}')
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in KEYS if k not in z.files]
        if missing:
            raise LogitsError(f'{path}: missing keys {missing}')
        arr = {k: z[k] for k in KEYS}
    lg = arr['logits']
    n = lg.shape[0]
    if lg.ndim != 2 or lg.shape[1] != len(classes):
        raise LogitsError(f'{path}: logits have shape {lg.shape}, expected [N, {len(classes)}]')
    for k in KEYS[1:]:
        if arr[k].shape != (n,):
            raise LogitsError(f'{path}: {k} has shape {arr[k].shape}, expected ({n},)')
    labels = [int(x) for x in arr['labels'].tolist()]
    gt = [int(x) for x in arr['gt'].tolist()]
    bad = [i for i, (y, g) in enumerate(zip(labels, gt)) if not (0 <= y < len(classes) and classes[y] == g)]
    if bad:
        raise LogitsError(
            f'{path}: {len(bad)} rows where labels/gt do not match classes {list(classes)} (e.g. row {bad[0]})'
        )
    return LogitSet(
        logits=lg.tolist(),
        labels=labels,
        gt=gt,
        case=[str(x) for x in arr['case'].tolist()],
        patient=[str(x) for x in arr['patient'].tolist()],
        joint=[str(x) for x in arr['joint'].tolist()],
        path=str(path),
        sha256=sha256_file(path),
    )


def save_logits(path: str | Path, logits: np.ndarray, labels, gt, pred, case, patient, joint) -> None:
    """Write a logit file (used by stage 4 and by ``predict``)."""
    np.savez(
        path,
        logits=np.asarray(logits, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        gt=np.asarray(gt, dtype=np.int64),
        pred=np.asarray(pred, dtype=np.int64),
        case=np.asarray(case),
        patient=np.asarray(patient),
        joint=np.asarray(joint),
    )
