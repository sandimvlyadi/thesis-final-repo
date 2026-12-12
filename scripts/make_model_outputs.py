#!/usr/bin/env python3
"""Build the model-output file experts see in phase 2 (see app/validation/model_outputs.py) and check it.

    uv run --extra app python scripts/make_model_outputs.py [--run NAME] [--seed N] [--out PATH] [--force]

Checks, before saving: grade, probabilities and range equal the run's ``predictions.csv`` on every row, and the
file holds no dataset labels. Also reports how far the CPU logits are from the stored (GPU) ones.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

import numpy as np
import pandas as pd

from settings import load_settings
from sim.catalog import discover_runs
from sim.forward import checkpoint_path, load_model
from sim.official import load_logits
from sim.recipe import load_recipe
from thesis_final.data.records import load_records
from thesis_final.data.transforms import read_roi
from thesis_final.logits import sha256_file
from validation.model_outputs import FORMAT, ModelOutputs, compute_cams, official_outputs

DEFAULT_RUN = '261210212642_done_rtx_final'  # protocol: experts see rtx_final, seed 42


def check_against_predictions(out: dict, pred_csv: Path, classes: list[int]) -> None:
    pred = pd.read_csv(pred_csv)
    key = pd.DataFrame({'case': out['case'], 'joint': out['joint'], 'i': np.arange(len(out['case']))})
    m = pred.merge(key, on=['case', 'joint'], how='outer', indicator=True)
    if (m['_merge'] != 'both').any() or len(m) != len(key):
        raise SystemExit(f'{pred_csv}: rows do not match the stored logits')
    i = m['i'].to_numpy()
    probs = np.stack([m[f'p_{g}'].to_numpy() for g in classes], axis=1)
    checks = {
        'grade': np.array_equal(out['grade'][i], m['pred_grade'].to_numpy()),
        'probs': np.allclose(out['probs'][i], probs, rtol=0, atol=1e-9),
        'range': np.array_equal(out['lo'][i], m['set_lo'].to_numpy())
        and np.array_equal(out['hi'][i], m['set_hi'].to_numpy()),
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise SystemExit(f'differs from {pred_csv.name}: {", ".join(bad)}')
    print(f'predictions.csv: {len(m)} rows, grade/probabilities/range all equal')


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--run', default=DEFAULT_RUN)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)

    s = load_settings()
    info = next((r for r in discover_runs(s.runs_root) if r.name == args.run), None)
    if info is None or info.weights_run is None or args.seed not in info.seeds:
        print(f'run {args.run} seed {args.seed}: not found, or no weights', file=sys.stderr)
        return 1
    out_path = args.out or s.validation_dir / f'model_{args.run}_s{args.seed}.npz'
    if out_path.exists() and not args.force:
        print(f'{out_path} exists. Use --force to replace it.', file=sys.stderr)
        return 1
    classes = list(s.classes)

    off = official_outputs(info.path, info.weights_run, args.seed, args.split, classes)
    check_against_predictions(off, info.path / f's{args.seed}' / 'predictions.csv', classes)

    recipe = load_recipe(info.weights_run)
    paths = {(r['case'], r['joint']): r['img_path'] for r in load_records(s.be_root, args.split, list(s.joints))}
    t0 = time.time()
    images = np.stack(
        [
            read_roi(paths[(c, j)], recipe.input_size, recipe.resize_mode, recipe.resize_impl)
            for c, j in zip(off['case'], off['joint'], strict=True)
        ]
    )
    ckpt = checkpoint_path(info.weights_run, args.seed)
    model = load_model(ckpt, recipe.cfg.backbone, len(classes))
    cam, cpu_logits = compute_cams(model, images, recipe.in_channels, recipe.normalize)
    stored = load_logits(info.weights_run, args.seed, args.split)['logits']
    dz = np.abs(cpu_logits - stored)
    cam_check = np.abs(cam.mean(axis=(2, 3)) - cpu_logits).max()
    print(
        f'CAM: {len(images)} joints in {time.time() - t0:.0f} s | mean(CAM) = CPU logit within {cam_check:.1e} | '
        f'CPU vs stored logits: median {np.median(dz):.4f}, max {dz.max():.4f}'
    )

    meta = {
        'format': FORMAT,
        'run': info.name,
        'weights_run': info.weights_run.name,
        'seed': args.seed,
        'split': args.split,
        'T': float(off['T']),
        'alpha': info.alpha,
        'grouping': info.grouping,
        'weights_sha256': sha256_file(ckpt),
        'logits_sha256': sha256_file(info.weights_run / f's{args.seed}' / f'{args.split}_logits.npz'),
        'cpu_vs_stored_max_abs': float(dz.max()),
        'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    mo = ModelOutputs(
        case=off['case'],
        joint=off['joint'],
        classes=tuple(classes),
        grade=off['grade'],
        probs=off['probs'],
        in_set=off['in_set'],
        lo=off['lo'],
        hi=off['hi'],
        cam=cam.astype(np.float32),
        meta=meta,
    )
    mo.save(out_path)
    back = ModelOutputs.load(out_path)
    assert np.array_equal(back.grade, mo.grade) and np.allclose(back.cam, mo.cam)
    blue = float(np.mean(back.lo == back.hi))
    print(f'blue (one grade in range): {blue:.1%} | weights {meta["weights_sha256"][:16]} | saved {out_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
