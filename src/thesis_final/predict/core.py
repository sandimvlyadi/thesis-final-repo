"""Prediction on new joint ROIs: checkpoint + ``calibration.json`` per seed from a run folder -> grade, probabilities
after temperature scaling, and a conformal prediction range per joint.

Input: ``<images>/<case>/<joint>.<ext>`` (RAM-H1200 layout; joint names = ``data.joints``, extensions =
``data.image_exts`` in priority order). A folder that directly contains joint images is treated as one hand. If
``<images>/<data.annotation_file>`` exists, its grades fill the ``true_grade`` column (they are not used otherwise).

The path is the same as stages 4-6: preprocessing and backbone come from the model run's ``config.yaml`` (not the
default configuration), fp32 logits without autocast with batch size ``infer.batch_size``,
``p = softmax(logit / T)``, and the range ``{c : score_c <= q_c + score_tol}`` + top-1 -> ``[min, max]``. The
conformal coverage guarantee holds **per seed**, and only if the new images come from the same distribution as
the calibration data.

Seed ensemble (``predictions_ensemble.csv``): mean probability -> grade; range = union of the per-seed ranges
``[min set_lo, max set_hi]`` (conservative). The ensemble is not part of the evaluation protocol and has no
coverage guarantee of its own.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..config import Config, ConfigError
from ..logits import LogitsError, save_logits, sha256_file

ALLOWED_OVERRIDES = ('profile', 'groups.profile', 'run.name')


class PredictError(RuntimeError):
    pass


# ------------------------------------------------------------------ model from a run folder


def model_config(model_run: Path, current: DictConfig) -> DictConfig:
    """Recipe from ``<model_run>/config.yaml`` + machine profile and ``run.name`` from the current configuration."""
    saved = model_run / 'config.yaml'
    if not saved.is_file():
        raise PredictError(f'{saved} does not exist (--model-run must be a run folder of this repository)')
    cfg = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.load(saved))
    cfg.profile = current.profile
    cfg.groups.profile = current.groups.profile
    cfg.run.name = current.run.name
    cfg.run.resume = None
    return cfg


def check_overrides(overrides: list[str]) -> None:
    """The recipe always comes from the model run; only the machine (profile) and run name may be overridden."""
    bad = [
        o
        for o in overrides
        if not any(o.split('=', 1)[0] == k or o.split('=', 1)[0].startswith(k + '.') for k in ALLOWED_OVERRIDES)
    ]
    if bad:
        raise ConfigError(
            f'predict: the recipe is taken from the model run config.yaml; overrides {bad} rejected '
            f'(allowed: {", ".join(ALLOWED_OVERRIDES)})'
        )


def seed_assets(model_run: Path, seed: int) -> dict[str, Any]:
    """Checkpoint + calibration of one seed. Checkpoint: ``s<seed>/model_best.pt``, or the path recorded in
    ``infer.json`` (runs created with ``infer --checkpoint-dir``), whose SHA-256 must match."""
    sdir = model_run / f's{seed}'
    cal_path = sdir / 'calibration.json'
    if not cal_path.is_file():
        raise PredictError(
            f'{cal_path} does not exist: the model run must have completed stage 5 (run, '
            'train --evaluate, or infer --evaluate)'
        )
    ckpt = sdir / 'model_best.pt'
    if not ckpt.is_file():
        info_path = sdir / 'infer.json'
        if not info_path.is_file():
            raise PredictError(f'neither {ckpt} nor {info_path} exists')
        info = json.loads(info_path.read_text())
        ckpt = Path(info['checkpoint'])
        if not ckpt.is_absolute():
            ckpt = Path.cwd() / ckpt
        if not ckpt.is_file():
            raise PredictError(f'checkpoint {ckpt} (from {info_path}) does not exist')
        if sha256_file(ckpt) != info['checkpoint_sha256']:
            raise PredictError(f'checkpoint {ckpt}: SHA-256 differs from {info_path}')
    cal = json.loads(cal_path.read_text())
    return {
        'checkpoint': ckpt,
        'checkpoint_sha256': sha256_file(ckpt),
        'calibration': cal,
        'calibration_path': cal_path,
        'calibration_sha256': sha256_file(cal_path),
    }


# ------------------------------------------------------------------ input images


def scan_images(root: Path, cfg: DictConfig) -> tuple[list[dict], dict[str, Any]]:
    """Records per (hand, joint) from an image folder; order = annotation JSON order (if any), then alphabetical."""
    from ..data.records import parse_case

    if not root.is_dir():
        raise PredictError(f'--images {root} is not a folder')
    joints, exts = list(cfg.data.joints), tuple(cfg.data.image_exts)
    ann_path = root / cfg.data.annotation_file
    scores: dict[str, dict] = {}
    if ann_path.is_file():
        scores = {Path(k).stem: v for k, v in json.loads(ann_path.read_text()).items()}

    def has_joint_images(d: Path) -> bool:
        return any((d / f'{j}{e}').is_file() for j in joints for e in exts)

    if has_joint_images(root):
        case_dirs = [root]
    else:
        dirs = {d.name: d for d in root.iterdir() if d.is_dir() and has_joint_images(d)}
        order = [c for c in scores if c in dirs] + sorted(c for c in dirs if c not in scores)
        case_dirs = [dirs[c] for c in order]
    if not case_dirs:
        raise PredictError(
            f'no joint images in {root} (looked for <case>/<joint>{{{",".join(exts)}}}, joints: {", ".join(joints)})'
        )

    records, missing, ignored = [], {}, []
    for d in case_dirs:
        case = d.name
        try:
            patient = parse_case(case)['patient']
        except ValueError:
            patient = case
        case_scores = scores.get(case, {})
        absent = []
        for joint in joints:
            img = next((d / f'{joint}{e}' for e in exts if (d / f'{joint}{e}').is_file()), None)
            if img is None:
                absent.append(joint)
                continue
            key = f'{cfg.data.score_key_prefix}{joint}'
            records.append(
                {
                    'img_path': str(img),
                    'case': case,
                    'patient': patient,
                    'joint': joint,
                    'score': int(case_scores[key]) if key in case_scores else None,
                }
            )
        if absent:
            missing[case] = absent
        known = {f'{j}{e}' for j in joints for e in exts}
        ignored += [
            str(p.relative_to(root))
            for p in sorted(d.iterdir())
            if p.is_file() and p.name not in known and p.suffix.lower() in {e.lower() for e in exts}
        ]
    report = {
        'images_dir': str(root),
        'n_cases': len(case_dirs),
        'n_joints': len(records),
        'n_labelled': sum(r['score'] is not None for r in records),
        'annotation_file': str(ann_path) if scores else None,
        'missing_joints': missing,
        'ignored_files': ignored,
    }
    return records, report


# ------------------------------------------------------------------ prediction


def seed_rows(records: list[dict], logits: np.ndarray, cal: dict[str, Any], classes: list[int]) -> list[dict]:
    """``predictions.csv`` rows (same columns and arithmetic as stage 6, ``evaluate_seed``)."""
    from ..calibrate.core import argmax, cal_probs
    from ..evaluate.metrics import conformal_ranges

    if cal.get('output', 'range') != 'range':
        raise SystemExit('predict reports a range; this run uses calibrate.output=set (appendix only)')
    p_ts = cal_probs(logits.tolist(), cal)  # same as load_logits + evaluate_seed
    sargs = (cal.get('score', 'aps'), cal.get('raps_lambda', 0.0), cal.get('raps_kreg', 0))
    ranges = conformal_ranges(p_ts, cal['q_grade'], cal['score_tol'], *sargs)
    return [
        {
            'case': r['case'],
            'patient': r['patient'],
            'joint': r['joint'],
            'pred_grade': classes[argmax(p)],
            **{f'p_{g}': p[c] for c, g in enumerate(classes)},
            'set_lo': classes[lo],
            'set_hi': classes[hi],
            'set_size': hi - lo + 1,
            'true_grade': r['score'] if r['score'] is not None else '',
        }
        for r, p, (lo, hi) in zip(records, p_ts, ranges)
    ]


def ensemble_rows(per_seed: dict[int, list[dict]], classes: list[int]) -> list[dict]:
    """Mean probability over seeds -> grade; range = ``[min set_lo, max set_hi]``."""
    from ..calibrate.core import argmax

    seeds = list(per_seed)
    idx = {g: i for i, g in enumerate(classes)}
    out = []
    for rows in zip(*per_seed.values()):
        p = [statistics.fmean(r[f'p_{g}'] for r in rows) for g in classes]
        lo = min(idx[r['set_lo']] for r in rows)
        hi = max(idx[r['set_hi']] for r in rows)
        preds = [r['pred_grade'] for r in rows]
        out.append(
            {
                'case': rows[0]['case'],
                'patient': rows[0]['patient'],
                'joint': rows[0]['joint'],
                'pred_grade': classes[argmax(p)],
                **{f'p_{g}': p[c] for c, g in enumerate(classes)},
                'set_lo': classes[lo],
                'set_hi': classes[hi],
                'set_size': hi - lo + 1,
                **{f'pred_s{s}': pr for s, pr in zip(seeds, preds)},
                'seeds_agree': len(set(preds)) == 1,
                'true_grade': rows[0]['true_grade'],
            }
        )
    return out


def summarize(rows: list[dict]) -> dict[str, Any]:
    return {
        'pred_grade': dict(sorted(Counter(r['pred_grade'] for r in rows).items())),
        'mean_set_size': statistics.fmean(r['set_size'] for r in rows),
        'set_size': dict(sorted(Counter(r['set_size'] for r in rows).items())),
    }


def run_predict(
    cfg: DictConfig, model_run: Path, images: Path, out_dir: Path, log: Callable[[str], None] = print
) -> dict[str, Any]:
    """Write ``s<seed>/{predictions.csv,logits.npz}``, ``predictions_ensemble.csv`` and ``predict.json``."""
    from ..data.dataset import BEDataset, make_eval_loader
    from ..evaluate.pipeline import write_predictions
    from ..infer.core import load_checkpoint, predict_logits
    from ..runs import RUN_TZ

    classes = [int(c) for c in cfg.data.classes]
    seeds = list(cfg.run.seeds)
    assets = {s: seed_assets(model_run, s) for s in seeds}  # fail fast, before loading images
    records, scan = scan_images(images, cfg)
    log(
        f'images: {scan["n_cases"]} hands, {scan["n_joints"]} joints ({scan["n_labelled"]} labelled); '
        f'{len(scan["missing_joints"])} hands with missing joints'
    )
    t0 = time.time()
    ds = BEDataset.from_config(cfg, records, train=False)
    loader = make_eval_loader(ds, cfg.infer.batch_size, cfg.profile.workers, pin_memory=cfg.profile.device == 'cuda')
    log(f'images loaded ({time.time() - t0:.0f} s)')

    per_seed: dict[int, list[dict]] = {}
    seed_info: dict[str, Any] = {}
    for seed in seeds:
        a, t0 = assets[seed], time.time()
        model, meta = load_checkpoint(a['checkpoint'], cfg.backbone, len(classes), cfg.train.head)
        r = predict_logits(model, loader, cfg.profile.device, cfg.train.head, len(classes))
        if r['case'] != [x['case'] for x in records] or r['joint'] != [x['joint'] for x in records]:
            raise PredictError('loader output order differs from the records')
        sdir = out_dir / f's{seed}'
        sdir.mkdir(parents=True, exist_ok=True)
        save_logits(
            sdir / 'logits.npz',
            r['logits'],
            r['labels'],
            r['gt'],
            np.asarray(classes)[r['logits'].argmax(1)],
            r['case'],
            r['patient'],
            r['joint'],
        )
        rows = seed_rows(records, r['logits'], a['calibration'], classes)
        write_predictions(sdir / 'predictions.csv', rows)
        per_seed[seed] = rows
        seed_info[f's{seed}'] = {
            'checkpoint': str(a['checkpoint']),
            'checkpoint_sha256': a['checkpoint_sha256'],
            'checkpoint_epoch': meta.get('epoch'),
            'calibration': str(a['calibration_path']),
            'calibration_sha256': a['calibration_sha256'],
            'T': a['calibration']['T'],
            'q_grade': a['calibration']['q_grade'],
            'score_tol': a['calibration']['score_tol'],
            'alpha': a['calibration']['alpha'],
            'logits_sha256': sha256_file(sdir / 'logits.npz'),
            **summarize(rows),
            'seconds': round(time.time() - t0, 1),
        }
        log(
            f's{seed}: T={a["calibration"]["T"]:g} mean set size={seed_info[f"s{seed}"]["mean_set_size"]:.3f} '
            f'({time.time() - t0:.0f} s)'
        )

    ens = ensemble_rows(per_seed, classes)
    write_predictions(out_dir / 'predictions_ensemble.csv', ens)
    info = {
        'created': datetime.now(RUN_TZ).isoformat(timespec='seconds'),
        'model_run': str(model_run),
        'seeds': seeds,
        'input': scan,
        'per_seed': seed_info,
        'ensemble': {
            **summarize(ens),
            'seeds_agree': statistics.fmean(r['seeds_agree'] for r in ens),
            'note': 'mean probability over seeds; range = union of the per-seed ranges; '
            'not part of the evaluation protocol, no coverage guarantee of its own',
        },
    }
    (out_dir / 'predict.json').write_text(json.dumps(info, indent=2))
    log(
        f'ensemble of {len(seeds)} seeds: mean set size={info["ensemble"]["mean_set_size"]:.3f}, '
        f'seeds agree {info["ensemble"]["seeds_agree"]:.1%}'
    )
    return info


__all__ = ['LogitsError', 'PredictError', 'check_overrides', 'model_config', 'run_predict', 'scan_images']
