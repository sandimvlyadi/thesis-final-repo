"""Short Markdown report rendered from ``results.json``."""

from __future__ import annotations

from typing import Any


def _f(x: Any, nd: int = 4) -> str:
    return '—' if x is None else f'{x:.{nd}f}'


def _pct(x: Any) -> str:
    return '—' if x is None else f'{100 * x:.2f}%'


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
            f'| {s} | {r["temperature"]["per_seed"][s]:.1f} | {_f(c["bacc4"])} | {_f(c["qwk"])} | '
            f'{_f(c["recall_ge2"])} | {_f(b["ece"])} → {_f(a["ece"])} | {_pct(p["marginal_coverage"])} | '
            f'{_pct(p["coverage_ge2"])} | {_f(p["mean_set_size"])} | {_pct(p["singleton_share"])} '
            f'({p["set_size_counts"]["1"]}) |'
        )
    if r.get('bootstrap_ci'):
        lines += [
            '',
            '## 95% CI, patient-level bootstrap',
            '',
            '| Seed | ' + ' | '.join(r['bootstrap_ci'][seeds[0]]) + ' |',
            '|---|' + '---:|' * len(r['bootstrap_ci'][seeds[0]]),
        ]
        for s in seeds:
            ci = r['bootstrap_ci'][s]
            lines.append(f'| {s} | ' + ' | '.join(f'{lo:.4f}–{hi:.4f}' for lo, hi in ci.values()) + ' |')
    return '\n'.join(lines) + '\n'
