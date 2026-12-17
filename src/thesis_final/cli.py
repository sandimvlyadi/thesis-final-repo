"""Command line: ``python -m thesis_final <command> [key=value ...]``.

Commands:
  run       full pipeline: stage 2 (if confidence_split.mode != off) -> 3 -> 4 -> 5-6 in one run folder;
            run.resume=<folder> continues a run (finished seeds, matching logits and complete OOF folds are skipped)
  config    print the resolved configuration (YAML)
  check     pre-run environment check (data, splits, device, backbone contract)
  env       print the actual software/hardware environment (contents of env.json)
  confidence-split  stage 2 only (mode compute): OOF -> confidence_split/conf_split.csv (run.resume continues)
  train     stage 3: train each seed -> s<seed>/model_best.pt + history.csv (run.resume continues);
            confidence_split.mode=load|compute applies the stage-2 weights first
  infer     stage 4: checkpoints -> val/test logits -> new run folder
  evaluate  stages 5-6 from existing val/test logits -> new run folder
  figures   thesis figures of an evaluated run folder -> <run>/figures (also drawn automatically after stages
            5-6 unless figures.enabled=false)
  predict   new joint images (no labels) -> grade + conformal range per seed and for the seed ensemble, using the
            model, preprocessing and calibration of a run folder (--model-run)
  compare   evaluated run folders against a base run and the published benchmark: paired patient-level
            bootstrap of the seed means, Holm correction -> <base>/compare/compare.{json,md}
  cost      compute cost of the backbones of run folders (parameters, GMACs, fp32 inference time on one
            device, training time per seed) -> <base>/cost/cost.{json,md}

Examples: python -m thesis_final run profile=colab            # final model, 3 seeds
          python -m thesis_final run profile=gpu backbone=vit_small run.name=vit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ConfigError, compose, to_yaml
from .env import check_environment, collect_env
from .logits import LogitsError
from .noise.core import ConfidenceSplitError
from .predict.core import PredictError
from .sync import SyncError, push_run
from .train.core import TrainError


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='python -m thesis_final', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)

    p = sub.add_parser('config', help='print the resolved configuration')
    p.add_argument('overrides', nargs='*', help='key=value, e.g. backbone=vit_small train.lr=3e-4')

    p = sub.add_parser('check', help='environment check')
    p.add_argument('overrides', nargs='*')
    p.add_argument('--stage', type=int, choices=range(1, 7), help='stage to be run (determines the required splits)')
    p.add_argument('--splits', help='comma-separated required splits (overrides --stage), e.g. test')
    p.add_argument('--no-contract', action='store_true', help='skip the backbone contract forward pass')

    sub.add_parser('env', help='print the actual environment (JSON)')

    p = sub.add_parser('evaluate', help='stages 5-6 (TS + conformal + evaluation) from existing logits')
    p.add_argument('overrides', nargs='*', help='key=value, e.g. run.name=eval calibrate.alpha=0.2')
    p.add_argument('--logits-dir', required=True, help='folder containing s<seed>/{val,test}_logits.npz')

    p = sub.add_parser('infer', help='stage 4: checkpoint -> {val,test}_logits.npz per seed')
    p.add_argument('overrides', nargs='*', help='key=value, e.g. run.name=infer profile.device=cpu')
    p.add_argument('--checkpoint-dir', required=True, help='folder containing s<seed>/model_best.pt')
    p.add_argument('--evaluate', action='store_true', help='continue with stages 5-6 in the same run folder')

    p = sub.add_parser('confidence-split', help='stage 2 only: OOF -> conf_split.csv (mode compute)')
    p.add_argument('overrides', nargs='*', help='key=value, e.g. profile=colab run.name=cs-oof')

    p = sub.add_parser('train', help='stage 3: training per seed')
    p.add_argument(
        'overrides',
        nargs='*',
        help='key=value, e.g. profile=colab run.name=final; smoke test: data.limit=64 train.epochs=1',
    )
    p.add_argument(
        '--infer', action='store_true', help='continue with stage 4 (val/test logits) in the same run folder'
    )
    p.add_argument('--evaluate', action='store_true', help='continue with stages 4-6 in the same run folder')

    p = sub.add_parser('predict', help='new joint images -> grade + conformal range (model from a run folder)')
    p.add_argument('overrides', nargs='*', help='only profile=..., profile.*=..., run.name=...')
    p.add_argument(
        '--model-run',
        required=True,
        help='model run folder (with config.yaml and s<seed>/calibration.json), as a path or a name under runs/',
    )
    p.add_argument('--images', required=True, help='folder <case>/<joint>.bmp|png (RAM-H1200 layout)')

    p = sub.add_parser('figures', help='thesis figures of an evaluated run folder -> <run>/figures')
    p.add_argument('overrides', nargs='*', help='only figures.*=..., profile=..., e.g. figures.formats=[pdf]')
    p.add_argument(
        '--run', required=True, help='evaluated run folder (with results.json), as a path or a name under runs/'
    )

    p = sub.add_parser('compare', help='paired bootstrap + Holm: runs vs a base run and vs the benchmark')
    p.add_argument('overrides', nargs='*', help='only profile=... (where runs/ is)')
    p.add_argument('--base', required=True, help='base run folder, as a path or a name under runs/')
    p.add_argument('--vs', nargs='*', default=[], help='run folders compared with the base (paths or names)')
    p.add_argument('--no-benchmark', action='store_true', help='skip the comparison with the published benchmark')
    p.add_argument('--n-boot', type=int, default=2000, help='bootstrap resamples (default 2000)')
    p.add_argument('--seed', type=int, default=0, help='bootstrap RNG seed (default 0)')
    p.add_argument('--out', help='output folder (default <base>/compare)')

    p = sub.add_parser('cost', help='compute cost of the backbones of run folders (params, GMACs, time)')
    p.add_argument('overrides', nargs='*', help='only profile=... (where runs/ is)')
    p.add_argument('--base', required=True, help='base run folder, as a path or a name under runs/')
    p.add_argument('--vs', nargs='*', default=[], help='other run folders (paths or names)')
    p.add_argument('--device', default='cuda', help='inference timing device, the same for every run (default cuda)')
    p.add_argument('--warmup', type=int, default=10, help='untimed passes before timing (default 10)')
    p.add_argument('--iters', type=int, default=50, help='timed passes; the median is reported (default 50)')
    p.add_argument('--batch', type=int, default=32, help='batch size of the throughput timing (default 32)')
    p.add_argument('--out', help='output folder (default <base>/cost)')

    p = sub.add_parser('run', help='full pipeline, stages 2-6 (training, logits, TS + conformal, evaluation)')
    p.add_argument('overrides', nargs='*', help='key=value, e.g. profile=colab backbone=vit_small run.name=vit')
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == 'env':
            print(json.dumps(collect_env(), indent=2))
            return 0
        if args.command == 'confidence-split':
            args.overrides = ['confidence_split.mode=compute', *args.overrides]
        if args.command == 'predict':
            return _predict(args.overrides, args.model_run, Path(args.images).expanduser())
        cfg = compose(args.overrides)
        if args.command == 'config':
            print(to_yaml(cfg), end='')
            return 0
        if args.command == 'evaluate':
            return _evaluate(cfg, Path(args.logits_dir).expanduser())
        if args.command == 'figures':
            return _figures(cfg, args.run)
        if args.command == 'compare':
            return _compare(cfg, args)
        if args.command == 'cost':
            return _cost(cfg, args)
        if args.command == 'infer':
            return _infer(cfg, Path(args.checkpoint_dir).expanduser(), args.evaluate)
        if args.command == 'run':
            return _train(cfg, then_infer=True, then_evaluate=True)
        if args.command == 'train':
            return _train(cfg, args.infer or args.evaluate, args.evaluate)
        if args.command == 'confidence-split':
            return _confidence_split(cfg)
        splits = [s.strip() for s in args.splits.split(',') if s.strip()] if args.splits else None
        report = check_environment(cfg, stage=args.stage, splits=splits, contract=not args.no_contract)
        print(report.render())
        return 0 if report.ok else 1
    except (ConfigError, LogitsError, TrainError, SyncError, ConfidenceSplitError, PredictError) as exc:
        print(exc, file=sys.stderr)
        return 2


def _infer(cfg, ckpt_dir: Path, then_evaluate: bool) -> int:
    from .infer.core import find_checkpoint, run_infer
    from .runs import prepare_run_dir

    if not ckpt_dir.is_dir():
        raise LogitsError(f'--checkpoint-dir {ckpt_dir} does not exist')
    for seed in cfg.run.seeds:  # fail fast, before a run folder is created
        find_checkpoint(ckpt_dir, seed)
    report = check_environment(cfg, stage=4, contract=False)
    if not report.ok:
        print(report.render(), file=sys.stderr)
        return 1
    run_dir = prepare_run_dir(cfg)
    print(f'Run folder: {run_dir}')
    run_infer(cfg, ckpt_dir, run_dir)
    if then_evaluate:
        _report(cfg, run_dir, _run_evaluate(cfg, run_dir, run_dir))
    push_run(cfg, run_dir)
    return 0


def _train(cfg, then_infer: bool, then_evaluate: bool) -> int:
    from .infer.core import run_infer
    from .runs import prepare_run_dir
    from .train.core import run_train

    splits = ['train', 'val', 'test'] if then_infer else ['train', 'val']  # test is only read in stage 4
    report = check_environment(cfg, splits=splits, contract=False)
    if not report.ok:
        print(report.render(), file=sys.stderr)
        return 1
    run_dir = prepare_run_dir(cfg)
    print(f'Run folder: {run_dir}')
    info = run_train(cfg, run_dir)
    for key, i in info.items():
        print(f'Summary {key}: best epoch {i["best_epoch"]}, val {i["monitor"]}={i["best_val"][i["monitor"]]:.4f}')
    if then_infer:
        run_infer(cfg, run_dir, run_dir)
    if then_evaluate:
        _report(cfg, run_dir, _run_evaluate(cfg, run_dir, run_dir))
    if then_infer:
        push_run(cfg, run_dir)
    return 0


def _confidence_split(cfg) -> int:
    from .data.dataset import load_split
    from .noise.core import prepare_weights
    from .runs import prepare_run_dir

    if cfg.confidence_split.mode != 'compute':
        raise ConfigError('the confidence-split command requires confidence_split.mode=compute')
    report = check_environment(cfg, splits=['train'], contract=False)
    if not report.ok:
        print(report.render(), file=sys.stderr)
        return 1
    run_dir = prepare_run_dir(cfg)
    print(f'Run folder: {run_dir}')
    prepare_weights(cfg, run_dir, load_split(cfg, 'train'), after_fold=lambda: push_run(cfg, run_dir))
    push_run(cfg, run_dir)
    print(f'Weights: {run_dir / "confidence_split" / "conf_split.csv"}')
    return 0


def _predict(overrides: list[str], model_run: str, images: Path) -> int:
    from .predict.core import check_overrides, model_config, run_predict
    from .runs import prepare_run_dir, runs_root

    check_overrides(overrides)
    if not any(o.startswith('run.name=') for o in overrides):
        overrides = [*overrides, 'run.name=predict']
    cfg = compose(overrides)
    path = Path(model_run).expanduser()
    if not path.is_dir():
        path = runs_root(cfg) / model_run
    if not path.is_dir():
        raise PredictError(f'--model-run {model_run}: folder does not exist')
    pcfg = model_config(path.resolve(), cfg)
    run_dir = prepare_run_dir(pcfg)
    print(f'Run folder: {run_dir}')
    run_predict(pcfg, path.resolve(), images.resolve(), run_dir)
    push_run(pcfg, run_dir)
    print(f'Predictions: {run_dir}/s<seed>/predictions.csv, {run_dir / "predictions_ensemble.csv"}')
    return 0


def _run_evaluate(cfg, logits_dir: Path, run_dir: Path) -> dict:
    from .evaluate.pipeline import run_evaluate

    results = run_evaluate(cfg, logits_dir, run_dir)
    if cfg.figures.enabled:
        _draw_figures(cfg, run_dir)
    return results


def _draw_figures(cfg, run_dir: Path) -> dict:
    """Fail-soft: the figures never fail a run whose results are already written."""
    try:
        from .figures.core import make_figures

        return make_figures(run_dir, cfg.figures)
    except Exception as exc:  # noqa: BLE001 - e.g. matplotlib missing or an unreadable run folder
        print(f'Warning: figures were not drawn ({type(exc).__name__}: {exc})', file=sys.stderr)
        return {}


def _figures(cfg, run: str) -> int:
    from .runs import runs_root

    path = Path(run).expanduser()
    if not path.is_dir():
        path = runs_root(cfg) / run
    if not (path / 'results.json').is_file():
        raise LogitsError(f'--run {run}: no results.json (run stages 5-6 first)')
    from .figures.core import make_figures

    status = make_figures(path.resolve(), cfg.figures)
    for name, v in status.items():
        print(f'  {name}: {v}')
    print(f'Captions: {path / "figures" / "keterangan.md"}')
    return 1 if any(v.startswith('error') for v in status.values()) else 0


def _resolve_run(cfg, run: str, flag: str) -> Path:
    from .runs import runs_root

    path = Path(run).expanduser()
    if not path.is_dir():
        path = runs_root(cfg) / run
    if not (path / 'results.json').is_file():
        raise LogitsError(f'{flag} {run}: no results.json (run stages 5-6 first)')
    return path.resolve()


def _compare(cfg, args) -> int:
    from .compare import CompareError, run_compare

    base = _resolve_run(cfg, args.base, '--base')
    others = [_resolve_run(cfg, r, '--vs') for r in args.vs]
    out = Path(args.out).expanduser() if args.out else None
    try:
        result = run_compare(
            base, others, out_dir=out, benchmark=not args.no_benchmark, n_boot=args.n_boot, seed=args.seed
        )
    except CompareError as exc:
        print(exc, file=sys.stderr)
        return 2
    for fam in result['families']:
        sig = [r['metric'] for r in fam['rows'] if r['p_holm'] < 0.05]
        print(f'{fam["base"]} vs {fam["other"]}: significant after Holm: {", ".join(sig) or "none"}')
    print(f'Tables: {Path(result["out_dir"]) / "compare.md"}')
    return 0


def _cost(cfg, args) -> int:
    from .cost import CostError, run_cost

    base = _resolve_run(cfg, args.base, '--base')
    others = [_resolve_run(cfg, r, '--vs') for r in args.vs]
    out = Path(args.out).expanduser() if args.out else None
    try:
        result = run_cost(
            base, others, out_dir=out, device=args.device, warmup=args.warmup, iters=args.iters, batch=args.batch
        )
    except CostError as exc:
        print(exc, file=sys.stderr)
        return 2
    for row in result['rows']:
        print(
            f'{row["run"]} ({row["backbone"]}): {row["params"] / 1e6:.2f} M params, {row["gmacs"]:.3f} GMACs, '
            f'{row["latency_ms"]:.2f} ms (batch 1), {row["batch_ms_per_joint"]:.3f} ms/joint (batch {args.batch})'
        )
    print(f'Table: {Path(result["out_dir"]) / "cost.md"}')
    return 0


def _report(cfg, run_dir: Path, results: dict) -> None:
    m, cp = results['classification']['mean'], results['conformal']['mean']
    t = results['temperature']['mean']  # None with calibrate.method=vector
    print(
        f'Mean of {len(cfg.run.seeds)} seed(s): BACC4={m["bacc4"]:.4f} QWK={m["qwk"]:.4f} '
        f'T={"-" if t is None else f"{t:.4f}"} coverage={cp["marginal_coverage"]:.2%} '
        f'set size={cp["mean_set_size"]:.4f}'
    )
    print(f'Report: {run_dir / "report.md"}')


def _evaluate(cfg, logits_dir: Path) -> int:
    from .evaluate.pipeline import load_seed
    from .runs import prepare_run_dir

    if not logits_dir.is_dir():
        raise LogitsError(f'--logits-dir {logits_dir} does not exist')
    for seed in cfg.run.seeds:  # fail fast, before a run folder is created
        load_seed(logits_dir, seed, list(cfg.data.classes))
    run_dir = prepare_run_dir(cfg)
    print(f'Run folder: {run_dir}')
    _report(cfg, run_dir, _run_evaluate(cfg, logits_dir, run_dir))
    push_run(cfg, run_dir)
    return 0
