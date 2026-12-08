"""Stage 5: temperature scaling + conformal prediction. Uses VALIDATION logits only.

Plain Python with a fixed summation order, so that the numbers do not depend on BLAS or vectorisation and
are reproducible bit for bit on a given platform.
"""

from __future__ import annotations

import math
from typing import Any

from omegaconf import DictConfig

from ..logits import LogitSet

# ------------------------------------------------------------------ probabilities


def softmax_row(row: list[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    s = sum(exps)
    return [e / s for e in exps]


def temp_probs(logits: list[list[float]], t: float) -> list[list[float]]:
    """``softmax(logit / T)``: the only softmax used for outputs. T = 1.0 means no temperature scaling."""
    return [softmax_row([x / t for x in row]) for row in logits]


def argmax(p: list[float]) -> int:
    """Index of the first maximum."""
    return max(range(len(p)), key=lambda c: p[c])


# ------------------------------------------------------------------ validation split


def split_val(val: LogitSet, mode: str = 'alternate') -> tuple[list[int], list[int], list[str], list[str]]:
    """Sorted validation patients (as strings): half A = ``[::2]`` (TS), half B = the rest (conformal)."""
    if mode != 'alternate':
        raise ValueError(f'unknown calibrate.split={mode!r}')
    patients = sorted(set(val.patient))
    tune_p = set(patients[::2])
    tune_idx = [i for i, p in enumerate(val.patient) if p in tune_p]
    cal_idx = [i for i, p in enumerate(val.patient) if p not in tune_p]
    return tune_idx, cal_idx, [p for p in patients if p in tune_p], [p for p in patients if p not in tune_p]


# ------------------------------------------------------------------ temperature scaling


def t_grid(start: float, stop: float, step: float) -> list[float]:
    """Grid ``start + step*i`` (default 0.4..2.8, 25 values); note that e.g. 0.4 + 0.1*8 = 1.2000000000000002."""
    n = round((stop - start) / step) + 1
    return [start + step * i for i in range(n)]


def nll_at(logits: list[list[float]], labels: list[int], t: float) -> float:
    nll = 0.0
    for lg, y in zip(logits, labels):
        p = softmax_row([x / t for x in lg])
        nll -= math.log(max(p[y], 1e-12))
    return nll / len(labels)


def fit_temperature(logits: list[list[float]], labels: list[int], grid: list[float]) -> tuple[float, float]:
    """T with the smallest NLL (the first one on ties). Returns (T, NLL)."""
    best_t, best_nll = 1.0, 1e9
    for t in grid:
        nll = nll_at(logits, labels, t)
        if nll < best_nll:
            best_nll, best_t = nll, t
    return best_t, best_nll


# ------------------------------------------------------------------ conformal


def aps_scores(p: list[float]) -> list[float]:
    """Non-randomised APS score: sum of the probabilities ranked above class c (descending) + p_c."""
    order = sorted(range(len(p)), key=lambda c: -p[c])
    s_row = [0.0] * len(p)
    cum = 0.0
    for c in order:
        s_row[c] = cum + p[c]
        cum += p[c]
    return s_row


def q_emp(vals: list[float], alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest value (index clamped to [0, n-1]); empty -> 1.0."""
    if not vals:
        return 1.0
    sv = sorted(vals)
    n = len(sv)
    idx = min(n - 1, max(0, math.ceil((n + 1) * (1.0 - alpha)) - 1))
    return sv[idx]


def thresholds(cal_probs: list[list[float]], cal_labels: list[int], alpha: float, grouping: str) -> list[float]:
    """Per-class thresholds: ``mondrian_grade`` = one per true grade; ``marginal`` = one global threshold."""
    k = len(cal_probs[0])
    cal_true = [aps_scores(p)[y] for p, y in zip(cal_probs, cal_labels)]
    if grouping == 'marginal':
        return [q_emp(cal_true, alpha)] * k
    if grouping == 'mondrian_grade':
        return [q_emp([s for s, y in zip(cal_true, cal_labels) if y == c], alpha) for c in range(k)]
    raise ValueError(f'unknown calibrate.grouping={grouping!r}')


def prediction_range(p: list[float], th: list[float], tol: float = 0.0) -> tuple[int, int]:
    """Set {c : score_c <= q_c + tol} plus the top-1 class, turned into the range [min, max].

    ``tol`` (``calibrate.score_tol``) makes the boundary exact: the APS score of the last-ranked class is the
    sum of all probabilities, i.e. 1, and a threshold can be 1 as well. Without a tolerance a comparison such as
    ``1.0000000000000002 <= 0.9999999999999999`` is decided by libm rounding, which differs between platforms.
    ``tol = 0`` keeps that strict, platform-dependent comparison.
    """
    s_row = aps_scores(p)
    top1 = argmax(p)
    in_set = [c for c in range(len(p)) if s_row[c] <= th[c] + tol or c == top1]
    return min(in_set), max(in_set)


# ------------------------------------------------------------------ stage 5


def calibrate(val: LogitSet, ccfg: DictConfig) -> dict[str, Any]:
    """Contents of ``calibration.json`` for one seed. Only validation logits are accepted."""
    tune_idx, cal_idx, tune_p, cal_p = split_val(val, ccfg.split)
    tune, cal = val.subset(tune_idx), val.subset(cal_idx)
    grid = t_grid(ccfg.t_grid.start, ccfg.t_grid.stop, ccfg.t_grid.step)
    t, nll = fit_temperature(tune.logits, tune.labels, grid)
    th = thresholds(temp_probs(cal.logits, t), cal.labels, ccfg.alpha, ccfg.grouping)
    return {
        'T': t,
        'tune_nll': nll,
        't_grid': grid,
        'alpha': ccfg.alpha,
        'grouping': ccfg.grouping,
        'q_grade': th,
        'score_tol': ccfg.score_tol,
        'split': ccfg.split,
        'n_tune': len(tune_idx),
        'n_cal': len(cal_idx),
        'tune_patients': tune_p,
        'cal_patients': cal_p,
        'val_logits': {'path': val.path, 'sha256': val.sha256},
    }
