"""Stages 5-6 per seed from logit files: calibration (validation) -> outputs + metrics (test) -> aggregation.

Expected layout: ``<logits_dir>/s<seed>/{val,test}_logits.npz`` (a run folder of this repository).
"""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from ..calibrate.core import argmax, cal_probs, calibrate, prediction_set, temp_probs
from ..logits import LogitsError, LogitSet, load_logits
from ..runs import RUN_TZ
from .metrics import (
    avg_dict,
    calibration_metrics,
    classification_metrics,
    conformal_metrics,
    conformal_ranges,
    patient_bootstrap_ci,
    patient_bootstrap_ci_mean,
)
from .report import render_report

SPLITS = ('val', 'test')


def find_seed_dir(logits_dir: Path, seed: int, marker: str = 'val_logits.npz') -> Path:
    """``<logits_dir>/s<seed>``; fails if it does not contain ``marker``."""
    d = logits_dir / f's{seed}'
    if not (d / marker).is_file():
        raise LogitsError(f'No {marker} for seed {seed} in {logits_dir} (looked for s{seed}/{marker})')
    return d


def load_seed(logits_dir: Path, seed: int, classes: list[int]) -> dict[str, LogitSet]:
    d = find_seed_dir(logits_dir, seed)
    return {split: load_logits(d / f'{split}_logits.npz', classes) for split in SPLITS}


def evaluate_seed(val: LogitSet, test: LogitSet, cfg: DictConfig) -> dict[str, Any]:
    """Stage 5 (validation only), then stage 6 (test). Returns the calibration, metrics and prediction rows."""
    classes = list(cfg.data.classes)
    cal = calibrate(val, cfg.calibrate, classes)  # the test split never enters calibration
    th, tol = cal['q_grade'], cal['score_tol']
    sargs = (cal['score'], cal['raps_lambda'], cal['raps_kreg'])

    p_raw = temp_probs(test.logits, 1.0)
    p_ts = cal_probs(test.logits, cal)  # 'ts' in the names below: the calibrated probabilities of any method
    pred = [classes[argmax(p)] for p in p_ts]
    ranges = conformal_ranges(p_ts, th, tol, *sargs)
    rows = [
        {
            'case': test.case[i],
            'patient': test.patient[i],
            'joint': test.joint[i],
            'pred_grade': pred[i],
            **{f'p_{g}': p_ts[i][c] for c, g in enumerate(classes)},
            'set_lo': classes[ranges[i][0]],
            'set_hi': classes[ranges[i][1]],
            'set_size': ranges[i][1] - ranges[i][0] + 1,
            'true_grade': test.gt[i],
        }
        for i in range(len(test))
    ]
    if cal['output'] == 'set':  # appendix (RUNBOOK section 11): the raw set, e.g. "0|2"
        for i, r in enumerate(rows):
            members = prediction_set(p_ts[i], th, tol, *sargs)
            r['set_members'] = '|'.join(str(classes[c]) for c in members)
            r['set_size'] = len(members)

    n_bins = cfg.evaluate.ece_bins
    out = {
        'calibration_json': cal,
        'classification': classification_metrics(test.gt, pred, classes),
        'calibration_before_ts': calibration_metrics(p_raw, test.labels, n_bins),
        'calibration_after_ts': calibration_metrics(p_ts, test.labels, n_bins),
        'conformal': conformal_metrics(p_ts, test.labels, test.gt, th, classes, tol, *sargs, cal['output']),
        'rows': rows,
    }
    if cfg.evaluate.n_boot > 0:
        out['bootstrap_ci'] = patient_bootstrap_ci(test.patient, test.gt, pred, classes, cfg.evaluate.n_boot)
    return out


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: repr(v) if isinstance(v, float) else v for k, v in r.items()})


def _pack(per_seed: dict[str, dict]) -> dict[str, Any]:
    return {'mean': avg_dict(list(per_seed.values())), 'per_seed': per_seed}


def _mean_ci(boot_rows: dict[str, list[tuple]], classes: list[int], n_boot: int, log=print) -> dict | None:
    """CI of the mean over seeds (patient-level bootstrap). None if the seeds do not share the same test joints."""
    seeds = list(boot_rows)
    ref = [r[:4] for r in boot_rows[seeds[0]]]
    for s in seeds[1:]:
        if [r[:4] for r in boot_rows[s]] != ref:
            log(f'Warning: test joints of {s} differ from {seeds[0]}; no CI of the mean over seeds')
            return None
    return patient_bootstrap_ci_mean(
        [r[2] for r in ref], [r[3] for r in ref], [[r[4] for r in boot_rows[s]] for s in seeds], classes, n_boot
    )


def run_evaluate(cfg: DictConfig, logits_dir: Path, run_dir: Path, log=print) -> dict[str, Any]:
    """Run stages 5-6 for all ``run.seeds``; write the outputs to ``run_dir``."""
    classes = list(cfg.data.classes)
    seeds = list(cfg.run.seeds)
    per: dict[str, dict] = {}
    sources: dict[str, dict] = {}
    boot_rows: dict[str, list[tuple]] = {}
    for seed in seeds:
        sets = load_seed(logits_dir, seed, classes)
        res = evaluate_seed(sets['val'], sets['test'], cfg)
        sdir = run_dir / f's{seed}'
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / 'calibration.json').write_text(json.dumps(res['calibration_json'], indent=2))
        rows = res.pop('rows')
        write_predictions(sdir / 'predictions.csv', rows)
        boot_rows[f's{seed}'] = [(r['case'], r['joint'], r['patient'], r['true_grade'], r['pred_grade']) for r in rows]
        per[f's{seed}'] = res
        sources[f's{seed}'] = {s: {'path': sets[s].path, 'sha256': sets[s].sha256, 'n': len(sets[s])} for s in SPLITS}
        c = res['classification']
        t_seed = res['calibration_json']['T']
        log(
            f's{seed}: T={"-" if t_seed is None else f"{t_seed:.1f}"} BACC4={c["bacc4"]:.4f} QWK={c["qwk"]:.4f} '
            f'set size={res["conformal"]["mean_set_size"]:.4f}'
        )

    temps = {k: v['calibration_json']['T'] for k, v in per.items()}
    mean_ci = _mean_ci(boot_rows, classes, cfg.evaluate.n_boot, log) if cfg.evaluate.n_boot > 0 else None
    results: dict[str, Any] = {
        'created': datetime.now(RUN_TZ).isoformat(timespec='seconds'),
        'seeds': seeds,
        'source_logits': {'dir': str(logits_dir), 'per_seed': sources},
        'calibrate': OmegaConf.to_container(cfg.calibrate, resolve=True),
        'temperature': {  # None with calibrate.method=vector (no temperature)
            'mean': None if None in temps.values() else statistics.mean(temps.values()),
            'per_seed': temps,
        },
        'thresholds': {
            k: {f: v['calibration_json'][f] for f in ('n_cal_grade', 'q_source', 'q_grade')} for k, v in per.items()
        },
        'classification': _pack({k: v['classification'] for k, v in per.items()}),
        'calibration': {
            'before_ts': _pack({k: v['calibration_before_ts'] for k, v in per.items()}),
            'after_ts': _pack({k: v['calibration_after_ts'] for k, v in per.items()}),
        },
        'conformal': _pack({k: v['conformal'] for k, v in per.items()}),
        'bootstrap_ci': {k: v['bootstrap_ci'] for k, v in per.items()} if cfg.evaluate.n_boot > 0 else None,
        'bootstrap_ci_mean': mean_ci,
    }
    (run_dir / 'results.json').write_text(json.dumps(results, indent=2))
    (run_dir / 'report.md').write_text(render_report(results, classes))
    return results
