"""Thesis figures: benchmark constants, number format, fail-soft drawing and the CLI hook after stages 5-6."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from thesis_final.cli import main as cli_main
from thesis_final.config import ConfigError, compose, recipe_diff
from thesis_final.evaluate.pipeline import run_evaluate
from thesis_final.figures import benchmark as bm
from thesis_final.figures import plots
from thesis_final.figures.core import make_figures
from thesis_final.figures.style import Style
from thesis_final.logits import save_logits

# Paper Table 25 (recall / precision per grade, %), BE, test split
TABLE25 = {
    'ResNet': ([87.36, 27.06, 7.41, 8.00, 49.18], [78.96, 28.61, 31.33, 9.09, 76.92]),
    'MedMamba': ([88.07, 25.38, 11.11, 4.00, 45.90], [79.50, 30.28, 26.17, 4.35, 62.22]),
}
FIGURE_FILES = {'kurva_pelatihan', 'matriks_konfusi', 'matriks_konfusi_per_seed', 'recall_presisi_per_grade',
                'diagram_reliabilitas', 'prediksi_konformal', 'forest_vs_benchmark', 'qwk_per_sendi',
                'total_be_per_tangan'}  # fmt: skip


def test_benchmark_confusion_matrices_reproduce_table25():
    for name, (rec, prec) in TABLE25.items():
        assert sum(map(sum, bm.CONFUSION[name])) == 4272
        r, p = bm.recall_precision(bm.CONFUSION[name])
        assert [round(100 * x, 2) for x in r] == rec
        assert [round(100 * x, 2) for x in p] == prec
    assert len(bm.JOINTS) == len(bm.JOINT_LABELS) == len(bm.QWK_PER_JOINT['ResNet']) == 16


def test_indonesian_number_format():
    st = Style(decimal_comma=True)
    assert st.num(4272, 0) == '4.272'
    assert st.num(0.449, 3) == '0,449'
    assert st.num(-0.03, 2) == '−0,03'
    assert st.pct(0.137) == '13,7'
    assert st.num(float('nan')) == '–'
    assert Style(decimal_comma=False).num(4272.5, 1) == '4,272.5'


def test_figures_config():
    cfg = compose(['profile=local'])
    assert cfg.figures.enabled and list(cfg.figures.formats) == ['pdf', 'png']
    assert recipe_diff(cfg, compose(['profile=local', 'figures.enabled=false', 'figures.font=Arial'])) == []
    with pytest.raises(ConfigError, match='figures.formats'):
        compose(['profile=local', 'figures.formats=[jpg]'])


# ------------------------------------------------------------------ synthetic run


def _split(path: Path, n_patients: int, rng: np.random.Generator) -> None:
    rows = []
    for p in range(n_patients):
        for j in bm.JOINTS:
            y = int(rng.choice(5, p=[0.55, 0.2, 0.1, 0.05, 0.1]))
            rows.append((f'JP_SYN_P{p:04d}_20200101_1_L', f'SYN_P{p:04d}', j, y))
    labels = np.array([r[3] for r in rows])
    logits = rng.normal(0, 1, (len(rows), 5)).astype(np.float32)
    logits[np.arange(len(rows)), labels] += 1.5
    gt = np.array([bm.CLASSES[y] for y in labels])
    save_logits(path, logits, labels, gt, gt, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])


@pytest.fixture
def logits_dir(tmp_path: Path) -> Path:
    """Two seeds with the same test joints (16 per hand), plus a training history for seed 42 only."""
    for seed in (42, 1337):
        d = tmp_path / 'logits' / f's{seed}'
        d.mkdir(parents=True)
        _split(d / 'val_logits.npz', 12, np.random.default_rng(seed))
        _split(d / 'test_logits.npz', 10, np.random.default_rng(7))
    d = tmp_path / 'logits' / 's42'
    (d / 'history.csv').write_text('epoch,train_loss,val_qwk,val_bacc5\n0,0.9,0.1,0.3\n1,0.7,0.3,0.4\n2,0.6,0.2,0.4\n')
    (d / 'train.json').write_text(json.dumps({'best_epoch': 1, 'monitor': 'qwk'}))
    return tmp_path / 'logits'


def _evaluate(logits_dir: Path, runs: Path, *extra: str) -> Path:
    rc = cli_main(['evaluate', '--logits-dir', str(logits_dir), 'profile=local', 'run.seeds=[42,1337]',
                   f'profile.runs_root={runs}', 'run.name=fig', *extra])  # fmt: skip
    assert rc == 0
    (run_dir,) = runs.iterdir()
    return run_dir


def test_evaluate_draws_every_figure(logits_dir: Path, tmp_path: Path):
    run_dir = _evaluate(logits_dir, tmp_path / 'runs', 'evaluate.n_boot=20')
    out = run_dir / 'figures'
    expected = {f'{n}.{e}' for n in FIGURE_FILES for e in ('pdf', 'png')} | {'keterangan.md'}
    assert {p.name for p in out.iterdir()} == expected
    assert all(p.stat().st_size > 1000 for p in out.iterdir())
    md = (out / 'keterangan.md').read_text()
    assert md.startswith(f'# Gambar untuk tesis: {run_dir.name}') and 'Tidak dibuat' not in md
    assert md.count('**Draf keterangan.**') == len(FIGURE_FILES)


def test_figures_skip_what_the_run_lacks(logits_dir: Path, tmp_path: Path):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    run_evaluate(compose(['profile=local', 'run.seeds=[42,1337]']), logits_dir, run_dir, log=lambda *_: None)
    for f in ('s42/history.csv', 's42/train.json', 's1337/test_logits.npz'):  # e.g. copied without them
        (logits_dir / f).unlink()
    status = make_figures(run_dir, compose(['profile=local', 'figures.formats=[png]']).figures, log=lambda *_: None)
    assert status['learning_curves'].startswith('skip')
    assert status['reliability_diagram'].startswith('skip')
    assert status['forest_vs_benchmark'].startswith('skip')  # n_boot = 0
    assert {k for k, v in status.items() if v == 'ok'} == {
        'confusion_matrix', 'confusion_matrix_per_seed', 'per_grade_recall_precision', 'conformal_summary',
        'per_joint_qwk', 'hand_total_be',
    }  # fmt: skip
    assert 'Tidak dibuat:' in (run_dir / 'figures' / 'keterangan.md').read_text()


def test_broken_figure_never_fails_the_run(logits_dir: Path, tmp_path: Path, monkeypatch, capsys):
    def broken(rd, st):
        raise RuntimeError('boom')

    monkeypatch.setattr(plots, 'FIGURES', (broken, plots.confusion_matrix))
    run_dir = _evaluate(logits_dir, tmp_path / 'runs')
    assert (run_dir / 'figures' / 'matriks_konfusi.pdf').is_file()
    assert 'figure broken failed: RuntimeError: boom' in capsys.readouterr().out
    assert cli_main(['figures', '--run', str(run_dir), 'profile=local']) == 1  # the command reports the error


def test_figures_disabled_and_cli(logits_dir: Path, tmp_path: Path, capsys):
    runs = tmp_path / 'runs'
    run_dir = _evaluate(logits_dir, runs, 'figures.enabled=false')
    assert not (run_dir / 'figures').exists()
    assert cli_main(['figures', '--run', run_dir.name, 'profile=local', f'profile.runs_root={runs}',
                     'figures.formats=[svg]']) == 0  # fmt: skip
    assert (run_dir / 'figures' / 'matriks_konfusi.svg').is_file()
    assert cli_main(['figures', '--run', 'nope', 'profile=local', f'profile.runs_root={runs}']) == 2
    assert 'no results.json' in capsys.readouterr().err


def test_figures_ignore_notebook_backend_from_env():
    """Colab exports MPLBACKEND=module://matplotlib_inline.backend_inline to every process. Without the
    matplotlib-inline package that value makes ``import matplotlib`` raise, so no run trained on Colab got figures."""
    import os
    import subprocess
    import sys

    env = {**os.environ, 'MPLBACKEND': 'module://matplotlib_inline.backend_inline'}
    code = 'import thesis_final.figures.style, matplotlib; print(matplotlib.get_backend())'
    out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().lower() == 'agg'
