"""Steps 9-12: the official numbers of one joint, from the run's stored logits and its calibration.

The stored logits (``s<seed>/<split>_logits.npz`` of the run that holds the weights) are the ones the pipeline used;
temperature scaling and the conformal range use the pipeline's own functions, so the result equals
``predictions.csv``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from thesis_final.calibrate.core import (
    aps_scores,
    argmax,
    nll_at,
    prediction_range,
    q_emp,
    softmax_row,
    split_val,
    temp_probs,
)
from thesis_final.logits import load_logits as load_logit_set


@dataclass
class Calibration:
    T: float
    alpha: float
    grouping: str
    groups: list[list[int]]  # class indices
    q: list[float]  # threshold per class index
    q_source: list[str]  # class | group | all
    n_cal: list[int]  # calibration joints per class index
    tol: float
    t_grid: list[float]  # candidate temperatures
    n_tune: int  # validation joints used to choose T
    min_class_n: int  # dgcp: a class needs this many calibration joints for its own threshold


@dataclass
class Official:
    logits: np.ndarray  # [K], stored
    label: int | None  # true class index (dataset), if known
    T: float
    p1: list[float]  # softmax(z), T = 1
    p: list[float]  # softmax(z / T)
    scores: list[float]  # APS score per class
    in_set: list[bool]  # score <= q + tol, or top-1
    lo: int  # range [lo, hi] in class indices
    hi: int
    top1: int


def load_calibration(run: Path, seed: int, classes: list[int]) -> Calibration:
    c = json.loads((run / f's{seed}' / 'calibration.json').read_text())
    to_idx = {g: i for i, g in enumerate(classes)}
    groups = [[to_idx[g] for g in grp] for grp in c.get('groups') or []]
    k = len(classes)
    return Calibration(
        T=float(c['T']),
        alpha=float(c['alpha']),
        grouping=c['grouping'],
        groups=groups,
        q=[float(v) for v in c['q_grade']],
        q_source=list(c.get('q_source') or ['class'] * k),
        n_cal=[int(v) for v in c.get('n_cal_grade') or [0] * k],
        tol=float(c.get('score_tol', 0.0)),
        t_grid=[float(v) for v in c.get('t_grid') or []],
        n_tune=int(c.get('n_tune', 0)),
        min_class_n=int(c.get('min_class_n', 0)),
    )


@dataclass
class TPoint:
    t: float
    nll: float  # mean negative log-likelihood of the true grade
    conf: float  # mean of the highest probability
    acc: float  # share of joints whose highest-probability grade is the true grade


@dataclass
class TGroup:
    n: int  # tune joints whose highest-probability grade is right (or wrong); the same for every T
    loss1: float  # sum of -ln p(true grade) at T = 1
    loss_t: float  # ... at the chosen T


@dataclass
class TSearch:
    rows: list[TPoint]  # one per candidate T
    n_tune: int  # validation joints used to choose T
    p_tune: int  # ... and their patients
    n_cal: int  # validation joints left for conformal prediction
    p_cal: int
    loss_sum: float  # sum of -ln p(true grade) over the tune joints at the chosen T
    right: TGroup  # tune joints predicted right
    wrong: TGroup  # ... and wrong


def t_search(weights_run: Path, seed: int, grid: list[float], t_best: float) -> TSearch | None:
    """How calibration chose T: every candidate on the tune half of the validation split, or ``None``.

    Same data and functions as ``thesis_final.calibrate``: the validation logits of the run that holds the
    weights, split by patient (``split_val``), NLL from ``nll_at``.
    """
    path = weights_run / f's{seed}' / 'val_logits.npz'
    if not grid or not path.is_file():
        return None
    val = load_logit_set(path)
    tune_idx, cal_idx, tune_p, cal_p = split_val(val)
    tune = val.subset(tune_idx)
    rows = []
    for t in grid:
        probs = temp_probs(tune.logits, t)
        n = len(probs)
        rows.append(
            TPoint(
                t,
                nll_at(tune.logits, tune.labels, t),
                sum(max(r) for r in probs) / n,
                sum(argmax(r) == y for r, y in zip(probs, tune.labels, strict=True)) / n,
            )
        )
    p1, pt = temp_probs(tune.logits, 1.0), temp_probs(tune.logits, t_best)
    groups = {True: TGroup(0, 0.0, 0.0), False: TGroup(0, 0.0, 0.0)}
    for a, b, y in zip(p1, pt, tune.labels, strict=True):
        g = groups[argmax(a) == y]
        g.n += 1
        g.loss1 -= math.log(max(a[y], 1e-12))
        g.loss_t -= math.log(max(b[y], 1e-12))
    loss_sum = groups[True].loss_t + groups[False].loss_t
    return TSearch(rows, len(tune_idx), len(tune_p), len(cal_idx), len(cal_p), loss_sum, groups[True], groups[False])


@dataclass
class CalScores:
    scores: list[float]  # APS score of the true grade, one per calibration joint
    labels: list[int]  # true class index of each calibration joint
    alpha: float

    def of(self, members: list[int]) -> list[float]:
        """Scores of the calibration joints whose true class is one of ``members``, sorted."""
        keep = set(members)
        return sorted(s for s, y in zip(self.scores, self.labels, strict=True) if y in keep)

    def rank(self, n: int) -> int:
        """Position (1-based) of the threshold among ``n`` sorted scores: ceil((n + 1)(1 - alpha))."""
        return math.ceil((n + 1) * (1.0 - self.alpha))

    def q(self, members: list[int]) -> float:
        return q_emp(self.of(members), self.alpha)


def cal_scores(weights_run: Path, seed: int, t: float, alpha: float) -> CalScores | None:
    """The calibration half of the validation split as conformal prediction saw it, or ``None``.

    Same data and functions as ``thesis_final.calibrate``: probabilities ``softmax(z / T)`` of the joints that
    ``split_val`` leaves for conformal prediction, and the APS score of each joint's true grade.
    """
    path = weights_run / f's{seed}' / 'val_logits.npz'
    if not path.is_file():
        return None
    val = load_logit_set(path)
    cal = val.subset(split_val(val)[1])
    probs = temp_probs(cal.logits, t)
    return CalScores([aps_scores(p)[y] for p, y in zip(probs, cal.labels, strict=True)], list(cal.labels), alpha)


def load_logits(weights_run: Path, seed: int, split: str) -> dict[str, np.ndarray]:
    with np.load(weights_run / f's{seed}' / f'{split}_logits.npz', allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def find(stored: dict[str, np.ndarray], case: str, joint: str) -> int | None:
    hit = np.flatnonzero((stored['case'] == case) & (stored['joint'] == joint))
    return int(hit[0]) if hit.size else None


def official(z: np.ndarray, cal: Calibration, label: int | None = None) -> Official:
    zl = [float(v) for v in z]
    p1 = softmax_row(zl)
    p = softmax_row([v / cal.T for v in zl])
    scores = aps_scores(p)
    top1 = argmax(p)
    in_set = [scores[c] <= cal.q[c] + cal.tol or c == top1 for c in range(len(p))]
    lo, hi = prediction_range(p, cal.q, cal.tol)
    return Official(np.asarray(z), label, cal.T, p1, p, scores, in_set, lo, hi, top1)
