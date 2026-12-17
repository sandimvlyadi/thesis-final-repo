"""Short Markdown report rendered from ``results.json``."""

from __future__ import annotations

from typing import Any


def _f(x: Any, nd: int = 4) -> str:
    return '—' if x is None else f'{x:.{nd}f}'


def _t1(x: Any) -> str:
    """Temperature of one seed: one decimal (grid step 0.1), '—' without a temperature (vector scaling)."""
    return '—' if x is None else f'{x:.1f}'


def _pct(x: Any) -> str:
    return '—' if x is None else f'{100 * x:.2f}%'


def _threshold_lines(r: dict[str, Any], g: list[str]) -> list[str]:
    """Groups and, per seed, the calibration joints and threshold source of each grade."""
    c = r['calibrate']
    out = ['']
    if c['grouping'] == 'dgcp':
        out.append(
            f'- Groups (SvdH): {c["groups"]}; a grade with < {c["min_class_n"]} joints in calibration uses its group.'
        )
    for seed, t in (r.get('thresholds') or {}).items():
        cells = ', '.join(
            f'G{k}: n={n} {src} q={q:.4g}' for k, n, src, q in zip(g, t['n_cal_grade'], t['q_source'], t['q_grade'])
        )
        out.append(f'- Thresholds {seed}: {cells}.')
    return out


def render_report(r: dict[str, Any], classes: list[int]) -> str:
    seeds = [f's{s}' for s in r['seeds']]
    cls_m, cal_b, cal_a, cp = (
        r['classification']['mean'],
        r['calibration']['before_ts']['mean'],
        r['calibration']['after_ts']['mean'],
        r['conformal']['mean'],
    )
    g = [str(c) for c in classes]
    lines = [
        '# Evaluation results (stages 5–6)',
        '',
        f'Seeds: {", ".join(seeds)} · logits: `{r["source_logits"]["dir"]}`',
        f'Calibration: TS grid {r["calibrate"]["t_grid"]}, {r["calibrate"]["grouping"]}, '
        f'α = {r["calibrate"]["alpha"]}, score_tol = {r["calibrate"]["score_tol"]:g}, '
        f'validation split `{r["calibrate"]["split"]}`. '
        f'N test = {cls_m["n_joints"]:.0f} joints.',
        *_threshold_lines(r, g),
        '',
        f'## Mean over {len(seeds)} seed(s)',
        '',
        '| Metric | Value |',
        '|---|---:|',
        f'| BACC4 | {_f(cls_m["bacc4"])} |',
        f'| BACC5 | {_f(cls_m["bacc5"])} |',
        f'| QWK / QWK4 | {_f(cls_m["qwk"])} / {_f(cls_m["qwk4"])} |',
        f'| MAE (class index / SvdH) | {_f(cls_m["mae"])} / {_f(cls_m["mae_svdh"])} |',
        f'| Macro-F1 | {_f(cls_m["macro_f1"])} |',
        f'| Recall grade ≥ 2 | {_f(cls_m["recall_ge2"])} |',
        f'| ACC / W1-ACC (within 1 SvdH point) | {_f(cls_m["acc"])} / {_f(cls_m["w1_acc"])} |',
        f'| P/N-SEN / P/N-ACC (score 0 vs > 0) | {_f(cls_m["pn_sen"])} / {_f(cls_m["pn_acc"])} |',
        '| Recall per grade | ' + ' / '.join(f'G{k}={_pct(cls_m["recall_per_grade"][k])}' for k in g) + ' |',
        f'| T (mean) | {_f(r["temperature"]["mean"])} |',
        f'| ECE (before → after TS) | {_f(cal_b["ece"])} → {_f(cal_a["ece"])} |',
        f'| Classwise ECE | {_f(cal_b["cw_ece"])} → {_f(cal_a["cw_ece"])} |',
        f'| NLL | {_f(cal_b["nll"])} → {_f(cal_a["nll"])} |',
        f'| Brier | {_f(cal_b["brier"])} → {_f(cal_a["brier"])} |',
        f'| Marginal coverage | {_pct(cp["marginal_coverage"])} |',
        f'| Coverage, grade ≥ 2 | {_pct(cp["coverage_ge2"])} |',
        '| Coverage per grade | ' + ' / '.join(f'G{k}={_pct(cp["coverage_per_grade"][k])}' for k in g) + ' |',
        f'| Mean set size | {_f(cp["mean_set_size"])} |',
        f'| Singleton share | {_pct(cp["singleton_share"])} |',
        '| Set size distribution (1..5) | '
        + ' / '.join(f'{k}: {_pct(v)}' for k, v in cp['set_size_distribution'].items())
        + ' |',
        f'| Singleton: BACC4 / QWK | {_f(cp["singleton_subset_metrics"]["bacc4"])} / '
        f'{_f(cp["singleton_subset_metrics"]["qwk"])} |',
        '',
        '## Per seed',
        '',
        '| Seed | T | BACC4 | QWK | Rec ≥ 2 | ECE (before → after) | Marg. coverage | Cov. ≥ 2 | Set size '
        '| Singleton |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for s in seeds:
        c = r['classification']['per_seed'][s]
        b, a = r['calibration']['before_ts']['per_seed'][s], r['calibration']['after_ts']['per_seed'][s]
        p = r['conformal']['per_seed'][s]
        lines.append(
            f'| {s} | {_t1(r["temperature"]["per_seed"][s])} | {_f(c["bacc4"])} | {_f(c["qwk"])} | '
            f'{_f(c["recall_ge2"])} | {_f(b["ece"])} → {_f(a["ece"])} | {_pct(p["marginal_coverage"])} | '
            f'{_pct(p["coverage_ge2"])} | {_f(p["mean_set_size"])} | {_pct(p["singleton_share"])} '
            f'({p["set_size_counts"]["1"]}) |'
        )
    lines += _benchmark_table(r, seeds)
    if r.get('bootstrap_ci'):
        keys = list(r['bootstrap_ci'][seeds[0]])
        lines += [
            '',
            '## 95% CI, patient-level bootstrap',
            '',
            '| Seed | ' + ' | '.join(keys) + ' |',
            '|---|' + '---:|' * len(keys),
        ]
        for s in seeds:
            ci = r['bootstrap_ci'][s]
            lines.append(f'| {s} | ' + ' | '.join(f'{ci[k][0]:.4f}–{ci[k][1]:.4f}' for k in keys) + ' |')
        if r.get('bootstrap_ci_mean'):
            ci = r['bootstrap_ci_mean']
            lines.append('| mean | ' + ' | '.join(f'{ci[k][0]:.4f}–{ci[k][1]:.4f}' for k in keys) + ' |')
    return '\n'.join(lines) + '\n'


# (key, column, percent?) in the order of Table 4 of the RAM-H1200 benchmark (Yang et al., arXiv:2605.05616)
BENCHMARK_COLS = (
    ('qwk', 'QWK', False),
    ('mae_svdh', 'MAE', False),
    ('bacc5', 'BACC (%)', True),
    ('acc', 'ACC (%)', True),
    ('w1_acc', 'W1-ACC (%)', True),
    ('pn_sen', 'P/N-SEN (%)', True),
    ('pn_acc', 'P/N-ACC (%)', True),
)


def _bench(x: Any, pct: bool) -> str:
    if x is None:
        return '—'
    return f'{100 * x:.2f}' if pct else f'{x:.4f}'


def _benchmark_table(r: dict[str, Any], seeds: list[str]) -> list[str]:
    """Test metrics with the definitions and units of the RAM-H1200 benchmark, so that they can be set side by
    side with its Table 4: QWK on the class index, MAE on the SvdH scale, BACC over the 5 grades."""
    cls = r['classification']
    lines = [
        '',
        '## RAM-H1200 benchmark protocol',
        '',
        'Definitions as in Yang et al., arXiv:2605.05616 (Table 4): QWK on the class index, MAE on the SvdH '
        'scale, BACC over the 5 grades, W1-ACC = within 1 SvdH point, P/N = score 0 vs > 0. '
        'The paper reports one run (seed 2026).',
        '',
        '| Seed | ' + ' | '.join(c for _, c, _ in BENCHMARK_COLS) + ' |',
        '|---|' + '---:|' * len(BENCHMARK_COLS),
    ]
    for s in seeds:
        c = cls['per_seed'][s]
        lines.append(f'| {s} | ' + ' | '.join(_bench(c.get(k), p) for k, _, p in BENCHMARK_COLS) + ' |')
    m = cls['mean']
    lines.append('| **mean** | ' + ' | '.join(_bench(m.get(k), p) for k, _, p in BENCHMARK_COLS) + ' |')
    ci = r.get('bootstrap_ci_mean')
    if ci:
        lines.append(
            '| mean, 95% CI | '
            + ' | '.join(f'{_bench(ci[k][0], p)}–{_bench(ci[k][1], p)}' for k, _, p in BENCHMARK_COLS)
            + ' |'
        )
    return lines
