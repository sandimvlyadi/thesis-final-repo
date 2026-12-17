"""Stage 6: classification, calibration and conformal metrics.

Plain Python with a fixed summation order (see ``calibrate.core``):

- classification: BACC4 (grades 3 and 5 merged), BACC5, QWK, QWK4, MAE (class index and SvdH scale),
  accuracy within one class, macro-F1, recall of grade >= 2, recall per grade, and the metrics of the
  RAM-H1200 benchmark (Yang et al., arXiv:2605.05616): ACC, W1-ACC (within one point on the SvdH scale),
  P/N-SEN and P/N-ACC (score 0 = negative, score > 0 = positive). The benchmark's QWK, BACC and MAE are
  ``qwk``, ``bacc5`` and ``mae_svdh``.
- calibration: top-label ECE, classwise ECE, NLL, Brier score
- conformal: coverage, prediction-range size, singleton share and metrics on singleton joints
- mean over seeds: ``statistics.mean``
"""

from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np

from ..calibrate.core import argmax, prediction_range, prediction_set


def level4(score: int) -> int:
    """Four levels {0, 1, 2, >=3}: grades 3 and 5 are merged."""
    return min(score, 3)


# ------------------------------------------------------------------ classification


def _qwk(cm: list[list[int]], n: int) -> float:
    k = len(cm)
    row_sums = [sum(cm[i]) for i in range(k)]
    col_sums = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            w = (i - j) ** 2
            num += w * cm[i][j]
            den += w * (row_sums[i] * col_sums[j] / n)
    return 1.0 - (num / den) if den > 1e-12 else 0.0


def classification_metrics(gt_scores: list[int], pred_scores: list[int], classes: list[int]) -> dict[str, Any]:
    """Metrics from SvdH grades (e.g. {0,1,2,3,5}). ``mae`` is on the class index; ``mae_svdh`` on the SvdH scale."""
    n = len(gt_scores)
    k = len(classes)
    if n == 0:
        return {'bacc4': 0.0, 'bacc5': 0.0, 'qwk': 0.0, 'mae': 0.0, 'acc_pm1': 0.0, 'macro_f1': 0.0, 'recall_ge2': 0.0,
                'acc': 0.0, 'w1_acc': 0.0, 'pn_sen': 0.0, 'pn_acc': 0.0}  # fmt: skip
    to_idx = {s: i for i, s in enumerate(classes)}

    c4_tot = [0, 0, 0, 0]
    c4_hit = [0, 0, 0, 0]
    cm4 = [[0] * 4 for _ in range(4)]
    cm = [[0] * k for _ in range(k)]
    abs_err = 0
    abs_svdh = 0
    pm1_hit = 0
    w1_hit = 0
    ge2_tot = 0
    ge2_hit = 0
    pos_tot = 0
    pos_hit = 0
    pn_hit = 0
    for g, p in zip(gt_scores, pred_scores):
        g4, p4 = level4(g), level4(p)
        c4_tot[g4] += 1
        cm4[g4][p4] += 1
        if g4 == p4:
            c4_hit[g4] += 1
        gi, pi = to_idx[g], to_idx[p]
        cm[gi][pi] += 1
        diff_idx = abs(gi - pi)
        abs_err += diff_idx
        abs_svdh += abs(g - p)
        if diff_idx <= 1:
            pm1_hit += 1
        if abs(g - p) <= 1:
            w1_hit += 1
        if (g > 0) == (p > 0):
            pn_hit += 1
        if g > 0:
            pos_tot += 1
            if p > 0:
                pos_hit += 1
        if g >= 2:
            ge2_tot += 1
            if p >= 2:
                ge2_hit += 1

    rec4 = [c4_hit[c] / c4_tot[c] for c in range(4) if c4_tot[c] > 0]
    bacc4 = sum(rec4) / len(rec4) if rec4 else 0.0

    rec5 = []
    f1s = []
    row_sums = [sum(cm[i]) for i in range(k)]
    col_sums = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    for i in range(k):
        if row_sums[i] > 0:
            rec5.append(cm[i][i] / row_sums[i])
        denom = row_sums[i] + col_sums[i]
        if denom > 0:
            f1s.append(2.0 * cm[i][i] / denom)
    bacc5 = sum(rec5) / len(rec5) if rec5 else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    return {
        'bacc4': bacc4,
        'bacc5': bacc5,
        'qwk': _qwk(cm, n),
        'mae': abs_err / n,
        'acc_pm1': pm1_hit / n,
        'macro_f1': macro_f1,
        'recall_ge2': ge2_hit / ge2_tot if ge2_tot > 0 else 0.0,
        'mae_svdh': abs_svdh / n,
        'recall_per_grade': {str(classes[c]): (cm[c][c] / row_sums[c] if row_sums[c] > 0 else 0.0) for c in range(k)},
        'n_joints': n,
        'qwk4': _qwk(cm4, n),
        'acc': sum(cm[i][i] for i in range(k)) / n,
        'w1_acc': w1_hit / n,
        'pn_sen': pos_hit / pos_tot if pos_tot > 0 else 0.0,
        'pn_acc': pn_hit / n,
        'confusion_matrix': cm,
    }


# ------------------------------------------------------------------ calibration


def _in_bin(x: float, b: int, n_bins: int) -> bool:
    b0, b1 = b / n_bins, (b + 1) / n_bins
    return b0 < x <= b1 if b > 0 else b0 <= x <= b1


def calibration_metrics(probs: list[list[float]], labels: list[int], n_bins: int = 15) -> dict[str, float]:
    """NLL, Brier (summed over classes), top-label ECE and classwise ECE (mean over classes); equal-width bins."""
    n = len(labels)
    k = len(probs[0])
    nll = 0.0
    brier = 0.0
    confs = []
    accs = []
    for p, y in zip(probs, labels):
        nll -= math.log(max(p[y], 1e-12))
        for c in range(k):
            t = 1.0 if c == y else 0.0
            brier += (p[c] - t) ** 2
        best_c = argmax(p)
        confs.append(p[best_c])
        accs.append(1.0 if best_c == y else 0.0)
    nll /= n
    brier /= n
    ece = 0.0
    for b in range(n_bins):
        idx = [i for i, cf in enumerate(confs) if _in_bin(cf, b, n_bins)]
        if idx:
            avg_acc = sum(accs[i] for i in idx) / len(idx)
            avg_cf = sum(confs[i] for i in idx) / len(idx)
            ece += (len(idx) / n) * abs(avg_acc - avg_cf)
    cw_ece = 0.0
    for c in range(k):
        c_ece = 0.0
        for b in range(n_bins):
            idx = [i for i in range(n) if _in_bin(probs[i][c], b, n_bins)]
            if idx:
                avg_y = sum(1.0 if labels[i] == c else 0.0 for i in idx) / len(idx)
                avg_p = sum(probs[i][c] for i in idx) / len(idx)
                c_ece += (len(idx) / n) * abs(avg_y - avg_p)
        cw_ece += c_ece / k
    return {'nll': nll, 'brier': brier, 'ece': ece, 'cw_ece': cw_ece}


# ------------------------------------------------------------------ conformal


def conformal_ranges(
    probs: list[list[float]], th: list[float], tol: float = 0.0, score: str = 'aps', lam: float = 0.0, kreg: int = 0
) -> list[tuple[int, int]]:
    return [prediction_range(p, th, tol, score, lam, kreg) for p in probs]


def conformal_metrics(
    probs: list[list[float]],
    labels: list[int],
    gt_scores: list[int],
    th: list[float],
    classes: list[int],
    tol: float = 0.0,
    score: str = 'aps',
    lam: float = 0.0,
    kreg: int = 0,
    output: str = 'range',
) -> dict[str, Any]:
    """Coverage, size, size distribution 1..k, and metrics on singleton joints.

    ``output='range'`` (the final model) scores the range [min, max] of the set; ``output='set'`` scores the raw
    set and adds ``noncontiguous_share`` (sets with a gap, e.g. {0, 2}).
    """
    k = len(classes)
    covered_all: list[float] = []
    covered_ge2: list[float] = []
    cov_per_c: list[list[float]] = [[] for _ in range(k)]
    sizes: list[int] = []
    size_counts = dict.fromkeys(range(1, k + 1), 0)
    sing_gt: list[int] = []
    sing_pred: list[int] = []
    gaps = 0
    for p, y, g in zip(probs, labels, gt_scores):
        members = prediction_set(p, th, tol, score, lam, kreg)
        lo, hi = members[0], members[-1]
        if output == 'set':
            sz = len(members)
            cov = 1.0 if y in members else 0.0
            gaps += sz != hi - lo + 1
        else:
            sz = hi - lo + 1
            cov = 1.0 if lo <= y <= hi else 0.0
        covered_all.append(cov)
        cov_per_c[y].append(cov)
        if y >= 2:  # class index >= 2 = grade >= 2
            covered_ge2.append(cov)
        sizes.append(sz)
        size_counts[sz] += 1
        if sz == 1:
            sing_gt.append(g)
            sing_pred.append(classes[argmax(p)])

    n = len(sizes)
    sing_keys = ('bacc4', 'bacc5', 'qwk', 'mae', 'recall_ge2')
    if sing_gt:
        sm = classification_metrics(sing_gt, sing_pred, classes)
        singleton = {
            'n_singletons': len(sing_gt),
            'n_total': n,
            'proportion': len(sing_gt) / n,
            **{key: sm[key] for key in sing_keys},
        }
    else:
        singleton = {'n_singletons': 0, 'n_total': n, 'proportion': 0.0, **dict.fromkeys(sing_keys)}

    out: dict[str, Any] = {
        'marginal_coverage': sum(covered_all) / n,
        'coverage_ge2': sum(covered_ge2) / len(covered_ge2) if covered_ge2 else 0.0,
        'coverage_per_grade': {
            str(classes[c]): (sum(cov_per_c[c]) / len(cov_per_c[c]) if cov_per_c[c] else 0.0) for c in range(k)
        },
        'mean_set_size': sum(sizes) / n,
        'singleton_share': size_counts[1] / n,
        'set_size_distribution': {str(sz): size_counts[sz] / n for sz in range(1, k + 1)},
        'set_size_counts': {str(sz): size_counts[sz] for sz in range(1, k + 1)},
        'quantiles_per_grade': {str(classes[c]): th[c] for c in range(k)},
        'singleton_subset_metrics': singleton,
    }
    if output == 'set':
        out['noncontiguous_share'] = gaps / n
    return out


# ------------------------------------------------------------------ aggregation


def avg_dict(dlist: list[dict]) -> dict:
    """Mean over seeds of numeric values and of one level of nested dicts (``statistics.mean``)."""
    out: dict[str, Any] = {}
    for key, v in dlist[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = statistics.mean([d[key] for d in dlist])
        elif isinstance(v, dict):
            sub = {}
            for sk in v:
                vals = [d[key][sk] for d in dlist if d[key][sk] is not None]
                if vals and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
                    sub[sk] = statistics.mean(vals)
                else:
                    sub[sk] = None
            out[key] = sub
    return out


BOOT_KEYS = (
    'bacc4', 'bacc5', 'qwk', 'macro_f1', 'mae', 'recall_ge2',
    'mae_svdh', 'acc', 'w1_acc', 'pn_sen', 'pn_acc',
)  # fmt: skip


def _bootstrap(
    patients: list[str],
    gt_scores: list[int],
    preds: list[list[int]],
    classes: list[int],
    n_boot: int,
    seed: int,
    alpha: float,
) -> dict[str, list[float]]:
    """Patient-level (cluster) bootstrap of the mean over ``preds`` (one prediction list per model)."""
    pats = np.asarray(patients)
    gt = np.asarray(gt_scores, dtype=np.int64)
    pred_arrs = [np.asarray(p, dtype=np.int64) for p in preds]
    uniq = np.unique(pats)
    p_to_idx = {p: np.where(pats == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in BOOT_KEYS}
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([p_to_idx[p] for p in drawn])
        g = gt[idx].tolist()
        ms = [classification_metrics(g, pr[idx].tolist(), classes) for pr in pred_arrs]
        for key in BOOT_KEYS:
            samples[key].append(statistics.mean(m[key] for m in ms))
    lo, hi = 100 * (alpha / 2), 100 * (1 - alpha / 2)
    return {key: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] for key, v in samples.items()}


def patient_bootstrap_ci(
    patients: list[str],
    gt_scores: list[int],
    pred_scores: list[int],
    classes: list[int],
    n_boot: int,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, list[float]]:
    """95% confidence intervals from a patient-level (cluster) bootstrap."""
    return _bootstrap(patients, gt_scores, [pred_scores], classes, n_boot, seed, alpha)


def patient_bootstrap_ci_mean(
    patients: list[str],
    gt_scores: list[int],
    preds_per_seed: list[list[int]],
    classes: list[int],
    n_boot: int,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, list[float]]:
    """95% CI of the mean over seeds: every resample draws the same patients for all seeds.

    All prediction lists must refer to the same joints in the same order as ``patients`` and ``gt_scores``.
    """
    if any(len(p) != len(gt_scores) for p in preds_per_seed):
        raise ValueError('every prediction list must have one entry per joint')
    return _bootstrap(patients, gt_scores, preds_per_seed, classes, n_boot, seed, alpha)
