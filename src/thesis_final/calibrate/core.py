"""Stage 5: temperature scaling + grouped (DGCP) Mondrian conformal prediction. Uses VALIDATION logits only.

The final model uses ``calibrate.method=ts``, ``calibrate.score=aps`` and ``calibrate.output=range`` (the defaults).
The other values (LAC and RAPS scores, the raw set, no calibration, vector scaling) exist only for the appendix
comparisons of RUNBOOK section 11.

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


def vector_probs(logits: list[list[float]], w: list[float], b: list[float]) -> list[list[float]]:
    """Vector scaling (Guo et al., ICML 2017): ``softmax(w * logit + b)``, one scale and one bias per class."""
    return [softmax_row([wc * x + bc for x, wc, bc in zip(row, w, b)]) for row in logits]


def fit_vector(logits: list[list[float]], labels: list[int]) -> tuple[list[float], list[float], float]:
    """Vector scaling fitted by the mean NLL with L-BFGS from w = 1, b = 0. Returns (w, b, NLL).

    Appendix only (RUNBOOK section 11, B3b). The optimiser runs in numpy/scipy; the returned NLL is recomputed
    in plain Python from the fitted parameters.
    """
    import numpy as np
    from scipy.optimize import minimize

    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n, k = x.shape
    onehot = np.zeros((n, k))
    onehot[np.arange(n), y] = 1.0

    def f(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:k], theta[k:]
        z = x * w + b
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        g = (np.exp(logp) - onehot) / n  # d NLL / d z
        return float(-(logp * onehot).sum() / n), np.concatenate([(g * x).sum(axis=0), g.sum(axis=0)])

    res = minimize(f, np.concatenate([np.ones(k), np.zeros(k)]), jac=True, method='L-BFGS-B')
    w, b = [float(v) for v in res.x[:k]], [float(v) for v in res.x[k:]]
    p = vector_probs(logits, w, b)
    nll = -sum(math.log(max(pr[yy], 1e-12)) for pr, yy in zip(p, labels)) / len(labels)
    return w, b, nll


def cal_probs(logits: list[list[float]], cal: dict[str, Any]) -> list[list[float]]:
    """Calibrated probabilities from a ``calibration.json``: vector scaling, else ``softmax(logit / T)``."""
    if cal.get('method', 'ts') == 'vector':
        return vector_probs(logits, cal['vs_w'], cal['vs_b'])
    return temp_probs(logits, cal['T'])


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


def class_scores(p: list[float], score: str = 'aps', raps_lambda: float = 0.0, raps_kreg: int = 0) -> list[float]:
    """Conformity score of every class (lower = more plausible).

    - ``aps``: :func:`aps_scores` (the final model).
    - ``lac``: ``1 - p_c`` (Sadinle et al., JASA 2019).
    - ``raps``: APS + ``raps_lambda * max(0, rank_c - raps_kreg)`` with rank 1 = the most probable class
      (non-randomised RAPS, Angelopoulos et al., ICLR 2021).
    """
    if score == 'aps':
        return aps_scores(p)
    if score == 'lac':
        return [1.0 - pc for pc in p]
    if score == 'raps':
        s_row = aps_scores(p)
        order = sorted(range(len(p)), key=lambda c: -p[c])
        for rank, c in enumerate(order, start=1):
            s_row[c] += raps_lambda * max(0, rank - raps_kreg)
        return s_row
    raise ValueError(f'unknown calibrate.score={score!r}')


def q_emp(vals: list[float], alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest value, or ``inf`` when that rank exceeds n.

    With fewer than ``1/alpha - 1`` values (9 at alpha = 0.10) no finite threshold has the 1 - alpha coverage
    guarantee, so the class always enters the set (Ding et al., NeurIPS 2023, Sec. 1.2). An empty list gives
    ``inf`` as well.
    """
    n = len(vals)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return sorted(vals)[k - 1]


def class_sources(cal_labels: list[int], k: int, grouping: str, min_class_n: int = 0) -> list[str]:
    """Which calibration scores set each class's threshold: ``class``, ``group`` or ``all``."""
    if grouping == 'marginal':
        return ['all'] * k
    if grouping == 'mondrian_grade':
        return ['class'] * k
    if grouping == 'dgcp':
        n = [cal_labels.count(c) for c in range(k)]
        return ['class' if n[c] >= min_class_n else 'group' for c in range(k)]
    raise ValueError(f'unknown calibrate.grouping={grouping!r}')


def thresholds(
    cal_probs: list[list[float]],
    cal_labels: list[int],
    alpha: float,
    grouping: str,
    groups: list[list[int]] | None = None,
    min_class_n: int = 0,
    score: str = 'aps',
    raps_lambda: float = 0.0,
    raps_kreg: int = 0,
) -> list[float]:
    """Per-class thresholds of the conformity score (APS unless ``score`` says otherwise, see :func:`class_scores`).

    - ``marginal``: one threshold from all calibration scores.
    - ``mondrian_grade``: one threshold per true grade.
    - ``dgcp``: Dynamically Grouped Conformal Prediction (Papaioannou et al., TMLR 2026, Algorithm 1). A class with
      at least ``min_class_n`` calibration joints keeps its own threshold. A rarer class takes the threshold of
      the pooled scores of its group in ``groups`` (class indices, fixed a priori by severity).
    """
    k = len(cal_probs[0])
    cal_true = [class_scores(p, score, raps_lambda, raps_kreg)[y] for p, y in zip(cal_probs, cal_labels)]
    src = class_sources(cal_labels, k, grouping, min_class_n)
    group_of = {c: g for g in (groups or []) for c in g}
    if 'group' in src and any(c not in group_of for c in range(k)):
        raise ValueError('calibrate.groups must assign every class to a group')
    out = []
    for c in range(k):
        if src[c] == 'all':
            members = set(range(k))
        elif src[c] == 'class':
            members = {c}
        else:
            members = set(group_of[c])
        out.append(q_emp([s for s, y in zip(cal_true, cal_labels) if y in members], alpha))
    return out


def prediction_set(
    p: list[float], th: list[float], tol: float = 0.0, score: str = 'aps', raps_lambda: float = 0.0, raps_kreg: int = 0
) -> list[int]:
    """Classes with ``score_c <= q_c + tol``, plus the top-1 class (sorted class indices).

    ``tol`` (``calibrate.score_tol``) makes the boundary exact: the APS score of the last-ranked class is the
    sum of all probabilities, i.e. 1, and a threshold can be 1 as well. Without a tolerance a comparison such as
    ``1.0000000000000002 <= 0.9999999999999999`` is decided by libm rounding, which differs between platforms.
    ``tol = 0`` keeps that strict, platform-dependent comparison.
    """
    s_row = class_scores(p, score, raps_lambda, raps_kreg)
    top1 = argmax(p)
    return [c for c in range(len(p)) if s_row[c] <= th[c] + tol or c == top1]


def prediction_range(
    p: list[float], th: list[float], tol: float = 0.0, score: str = 'aps', raps_lambda: float = 0.0, raps_kreg: int = 0
) -> tuple[int, int]:
    """:func:`prediction_set` turned into the range [min, max] (the output of the final model)."""
    in_set = prediction_set(p, th, tol, score, raps_lambda, raps_kreg)
    return min(in_set), max(in_set)


# ------------------------------------------------------------------ stage 5


def group_indices(groups_svdh: list[list[int]], classes: list[int]) -> list[list[int]]:
    """``calibrate.groups`` (SvdH grades) -> class indices."""
    to_idx = {g: i for i, g in enumerate(classes)}
    return [[to_idx[g] for g in grp] for grp in groups_svdh]


def calibrate(
    val: LogitSet, ccfg: DictConfig, classes: list[int] | tuple[int, ...] = (0, 1, 2, 3, 5)
) -> dict[str, Any]:
    """Contents of ``calibration.json`` for one seed. Only validation logits are accepted."""
    tune_idx, cal_idx, tune_p, cal_p = split_val(val, ccfg.split)
    tune, cal = val.subset(tune_idx), val.subset(cal_idx)
    grid = t_grid(ccfg.t_grid.start, ccfg.t_grid.stop, ccfg.t_grid.step)
    method = ccfg.get('method', 'ts')
    extra: dict[str, Any] = {}
    if method == 'ts':
        t, nll = fit_temperature(tune.logits, tune.labels, grid)
    elif method == 'none':
        t, nll = 1.0, nll_at(tune.logits, tune.labels, 1.0)
    elif method == 'vector':
        w, b, nll = fit_vector(tune.logits, tune.labels)
        t, extra = None, {'vs_w': w, 'vs_b': b}
    else:
        raise ValueError(f'unknown calibrate.method={method!r}')
    score, output = ccfg.get('score', 'aps'), ccfg.get('output', 'range')
    lam, kreg = float(ccfg.get('raps_lambda', 0.0)), int(ccfg.get('raps_kreg', 0))
    groups = group_indices([list(g) for g in ccfg.groups], list(classes))
    probs_cal = cal_probs(cal.logits, {'method': method, 'T': t, **extra})
    th = thresholds(probs_cal, cal.labels, ccfg.alpha, ccfg.grouping, groups, ccfg.min_class_n, score, lam, kreg)
    k = len(classes)
    return {
        'T': t,
        'method': method,
        **extra,
        'score': score,
        'raps_lambda': lam,
        'raps_kreg': kreg,
        'output': output,
        'tune_nll': nll,
        't_grid': grid,
        'alpha': ccfg.alpha,
        'grouping': ccfg.grouping,
        'groups': [list(g) for g in ccfg.groups],
        'min_class_n': ccfg.min_class_n,
        'n_cal_grade': [cal.labels.count(c) for c in range(k)],
        'q_source': class_sources(cal.labels, k, ccfg.grouping, ccfg.min_class_n),
        'q_grade': th,
        'score_tol': ccfg.score_tol,
        'split': ccfg.split,
        'n_tune': len(tune_idx),
        'n_cal': len(cal_idx),
        'tune_patients': tune_p,
        'cal_patients': cal_p,
        'val_logits': {'path': val.path, 'sha256': val.sha256},
    }
