"""End-to-end smoke test of the ``run`` command on synthetic data: stages 3 -> 4 -> 5-6 in one run folder, then
``run.resume`` skips the completed training and logits."""

from __future__ import annotations

import json

from thesis_final.cli import main

from conftest import synthetic_overrides


def test_run_end_to_end_then_resume(synthetic_data, tmp_path, capsys):
    base = [*synthetic_overrides(synthetic_data, tmp_path), 'run.name=smoke']
    assert main(['check', '--stage', '3', '--no-contract', *base]) == 0
    assert main(['run', *base]) == 0
    (run_dir,) = tmp_path.iterdir()
    for name in ('model_best.pt', 'history.csv', 'train.json', 'val_logits.npz', 'test_logits.npz', 'infer.json',
                 'calibration.json', 'predictions.csv'):  # fmt: skip
        assert (run_dir / 's42' / name).is_file(), name
    results = json.loads((run_dir / 'results.json').read_text())
    assert results['classification']['mean']['n_joints'] == 64
    assert (run_dir / 'report.md').is_file()
    ckpt_mtime = (run_dir / 's42' / 'model_best.pt').stat().st_mtime_ns
    capsys.readouterr()

    assert main(['run', *base, f'run.resume={run_dir.name}']) == 0
    out = capsys.readouterr().out
    assert 'training already complete, skipped' in out and 'logits for this checkpoint already exist, skipped' in out
    assert (run_dir / 's42' / 'model_best.pt').stat().st_mtime_ns == ckpt_mtime
    assert json.loads((run_dir / 'results.json').read_text())['classification'] == results['classification']
