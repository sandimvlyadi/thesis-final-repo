"""Compare evaluated run folders on the test split: paired patient-level bootstrap with Holm correction.

For every comparison ``base - other`` the patients of the test split are resampled with replacement (the same
draw for every run and every seed), each run's metric is averaged over its seeds, and the difference is kept.
The two-sided p-value is ``2 * min(P(d <= 0), P(d >= 0))`` over the resamples, floored at ``1 / (n_boot + 1)``.

Against the published RAM-H1200 benchmark (Yang et al., arXiv:2605.05616, Table 4) only the base run is
resampled; the benchmark values are fixed numbers (one run, no predictions), so their own uncertainty is not
included.

Holm correction (step-down) is applied within each family, one family per comparison over its metrics
(``p_holm``), and once over all paired comparisons together (``p_holm_all``; benchmark families excluded).
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluate.metrics import classification_metrics
from ..figures.benchmark import SOURCE as BENCH_SOURCE
from ..figures.benchmark import TABLE4
from ..figures.data import RunData, load_run

# The seven metrics of the benchmark's Table 4: one Holm family per comparison.
METRICS = ('qwk', 'mae_svdh', 'bacc5', 'acc', 'w1_acc', 'pn_sen', 'pn_acc')
LOWER_IS_BETTER = frozenset({'mae', 'mae_svdh'})
LABELS = {
    'qwk': 'QWK', 'mae_svdh': 'MAE', 'bacc5': 'BACC', 'acc': 'ACC', 'w1_acc': 'W1-ACC',
    'pn_sen': 'P/N-SEN', 'pn_acc': 'P/N-ACC', 'bacc4': 'BACC4', 'macro_f1': 'Macro-F1', 'recall_ge2': 'Recall >=2',
    'mae': 'MAE (class)',
}  # fmt: skip


class CompareError(RuntimeError):
    pass


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1), in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p, kind='stable')):
        running = max(running, (m - rank) * float(p[i]))
        adj[i] = min(running, 1.0)
    return adj.tolist()


def boot_p(diffs: np.ndarray, n_boot: int) -> float:
    """Two-sided bootstrap p-value for H0: difference = 0, floored at 1 / (n_boot + 1)."""
    p = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return max(min(p, 1.0), 1.0 / (n_boot + 1))


def run_label(run_dir: Path) -> str:
    """Folder name without its ``yymmddHHMMSS_`` timestamp."""
    return re.sub(r'^\d{12}_', '', run_dir.name)


def _aligned(run: RunData) -> tuple[list[tuple[str, str]], list[str], list[int], list[list[int]]]:
    """Joint keys, patients, true grades and predictions per seed, sorted by (case, joint)."""
    keys: list[tuple[str, str]] | None = None
    patients: list[str] = []
    gt: list[int] = []
    preds: list[list[int]] = []
    for s in run.seeds:
        rows = sorted(run.preds[s], key=lambda r: (r['case'], r['joint']))
        k = [(r['case'], r['joint']) for r in rows]
        if keys is None:
            keys, patients, gt = k, [r['patient'] for r in rows], [r['true_grade'] for r in rows]
        elif k != keys or [r['true_grade'] for r in rows] != gt:
            raise CompareError(f'{run.run_dir}: seed {s} predicts other test joints than seed {run.seeds[0]}')
        preds.append([r['pred_grade'] for r in rows])
    if keys is None:
        raise CompareError(f'{run.run_dir}: no seeds')
    return keys, patients, gt, preds


def _mean_metrics(gt: list[int], preds: list[list[int]], classes: list[int], keys: tuple[str, ...]) -> dict:
    ms = [classification_metrics(gt, p, classes) for p in preds]
    return {k: statistics.mean(m[k] for m in ms) for k in keys}


def _bootstrap(runs: list[RunData], metrics: tuple[str, ...], n_boot: int, seed: int):
    """Point estimates and bootstrap samples [run][metric] -> array(n_boot), one shared patient draw."""
    aligned = [_aligned(r) for r in runs]
    keys0, patients, gt0, _ = aligned[0]
    classes = runs[0].classes
    for run, (k, _, g, _) in zip(runs[1:], aligned[1:]):
        if k != keys0 or g != gt0:
            raise CompareError(f'{run.run_dir} and {runs[0].run_dir} are not evaluated on the same test joints')
        if run.classes != classes:
            raise CompareError(f'{run.run_dir} has classes {run.classes}, {runs[0].run_dir} has {classes}')
    point = [_mean_metrics(gt0, a[3], classes, metrics) for a in aligned]
    pats = np.asarray(patients)
    gt = np.asarray(gt0, dtype=np.int64)
    pred_arrs = [[np.asarray(p, dtype=np.int64) for p in a[3]] for a in aligned]
    uniq = np.unique(pats)
    p_to_idx = {p: np.where(pats == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    samples = [{k: np.empty(n_boot) for k in metrics} for _ in runs]
    for b in range(n_boot):
        idx = np.concatenate([p_to_idx[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
        g = gt[idx].tolist()
        for i, preds in enumerate(pred_arrs):
            m = _mean_metrics(g, [p[idx].tolist() for p in preds], classes, metrics)
            for k in metrics:
                samples[i][k][b] = m[k]
    return point, samples, len(uniq), len(gt0)


def _ci(x: np.ndarray, alpha: float) -> list[float]:
    return [float(np.percentile(x, 100 * alpha / 2)), float(np.percentile(x, 100 * (1 - alpha / 2)))]


def _row(metric: str, a: float, b: float, d: np.ndarray, n_boot: int, alpha: float) -> dict[str, Any]:
    diff = a - b
    better = (diff < 0) if metric in LOWER_IS_BETTER else (diff > 0)
    return {
        'metric': metric,
        'base': a,
        'other': b,
        'diff': diff,
        'diff_ci': _ci(d, alpha),
        'p': boot_p(d, n_boot),
        'base_better': bool(better),
    }


def run_compare(
    base_dir: Path,
    other_dirs: list[Path],
    out_dir: Path | None = None,
    benchmark: bool = True,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    metrics: tuple[str, ...] = METRICS,
) -> dict[str, Any]:
    """Compare ``base_dir`` with every folder in ``other_dirs`` (and the benchmark); write compare.json/.md."""
    if n_boot < 1:
        raise CompareError('n_boot must be >= 1')
    if not other_dirs and not benchmark:
        raise CompareError('nothing to compare: give at least one other run or keep the benchmark')
    for d in [base_dir, *other_dirs]:
        if not (d / 'results.json').is_file():
            raise CompareError(f'{d} is not an evaluated run folder (results.json missing)')
    runs = [load_run(base_dir), *[load_run(d) for d in other_dirs]]
    point, samples, n_pat, n_joints = _bootstrap(runs, metrics, n_boot, seed)
    base_label = run_label(base_dir)
    families: list[dict[str, Any]] = []
    for i, other in enumerate(other_dirs, start=1):
        rows = [_row(k, point[0][k], point[i][k], samples[0][k] - samples[i][k], n_boot, alpha) for k in metrics]
        families.append({'kind': 'paired', 'base': base_label, 'other': run_label(other), 'rows': rows})
    if benchmark:
        for model, values in TABLE4.items():
            rows = [
                _row(k, point[0][k], values[k], samples[0][k] - values[k], n_boot, alpha)
                for k in metrics
                if k in values
            ]
            families.append({'kind': 'benchmark', 'base': base_label, 'other': model, 'rows': rows})
    for fam in families:
        for r, a in zip(fam['rows'], holm([r['p'] for r in fam['rows']])):
            r['p_holm'] = a
    paired = [r for f in families if f['kind'] == 'paired' for r in f['rows']]
    for r, a in zip(paired, holm([r['p'] for r in paired])):
        r['p_holm_all'] = a
    result: dict[str, Any] = {
        'base': {'dir': str(base_dir), 'label': base_label, 'seeds': runs[0].seeds},
        'others': [{'dir': str(d), 'label': run_label(d), 'seeds': r.seeds} for d, r in zip(other_dirs, runs[1:])],
        'n_boot': n_boot,
        'seed': seed,
        'alpha': alpha,
        'n_patients': n_pat,
        'n_joints': n_joints,
        'metrics': list(metrics),
        'benchmark_source': BENCH_SOURCE if benchmark else None,
        'ci_base': {k: _ci(samples[0][k], alpha) for k in metrics},
        'families': families,
    }
    out = out_dir or base_dir / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'compare.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'compare.md').write_text(render_markdown(result))
    result['out_dir'] = str(out)
    return result


def render_markdown(r: dict[str, Any]) -> str:
    lines = [
        f'# Comparison: {r["base"]["label"]}',
        '',
        f'Test split: {r["n_joints"]} joints, {r["n_patients"]} patients. Metrics are means over the seeds of each '
        f'run. Paired patient-level bootstrap, {r["n_boot"]} resamples (seed {r["seed"]}); '
        f'{round(100 * (1 - r["alpha"]))}% percentile CI of the difference; two-sided p-value.',
        '',
        'Difference = base - other. For MAE a negative difference favours the base. '
        '`p_holm`: Holm within the comparison (its metrics); `p_holm_all`: Holm over all paired comparisons. '
        'Significant = p_holm < 0.05.',
        '',
    ]
    if r['benchmark_source']:
        lines += [
            f'Benchmark values: {r["benchmark_source"]}, Table 4 (one run each). They are fixed numbers, so the '
            'p-value covers only the uncertainty of the base run.',
            '',
        ]
    for fam in r['families']:
        paired = fam['kind'] == 'paired'
        head = '| Metric | Base | Other | Difference [95% CI] | p | p_holm |' + (' p_holm_all |' if paired else '')
        lines += [
            f'## {fam["base"]} vs {fam["other"]}',
            '',
            head + ' Significant |',
            '|---|---:|---:|---|---:|---:|' + ('---:|' if paired else '') + '---|',
        ]
        for row in fam['rows']:
            lo, hi = row['diff_ci']
            sig = row['p_holm'] < 0.05
            verdict = ('yes, base better' if row['base_better'] else 'yes, other better') if sig else 'no'
            cells = [
                LABELS.get(row['metric'], row['metric']),
                f'{row["base"]:.4f}',
                f'{row["other"]:.4f}',
                f'{row["diff"]:+.4f} [{lo:+.4f}, {hi:+.4f}]',
                f'{row["p"]:.4f}',
                f'{row["p_holm"]:.4f}',
            ]
            if paired:
                cells.append(f'{row["p_holm_all"]:.4f}')
            cells.append(verdict)
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
    return '\n'.join(lines)
