"""One function per thesis figure. Each returns ``Figure(name, fig, caption, notes)`` or raises ``Skip``.

All labels are Indonesian. Panel titles carry the panel letter; the figure title belongs in the thesis caption,
for which ``caption`` is a draft (written to figures/keterangan.md together with ``notes``).
"""

from __future__ import annotations

import json
import math
import statistics
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..evaluate.metrics import classification_metrics
from . import benchmark as bm
from .data import RunData, read_history, read_test_logits
from .style import CMAP, GRID, MODEL_STYLE, OURS, REF, SEED_COLORS, SEED_LINES, TEXT, TEXT2, Style, light_grid
from .style import panel_title as title


class Skip(Exception):
    """The run lacks what this figure needs."""


@dataclass
class Figure:
    name: str
    fig: Any
    caption: str
    notes: list[str] = field(default_factory=list)


@contextmanager
def _quiet():
    """Silence NaN warnings: grades without predictions have an undefined precision."""
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        yield


def _seed_label(s: str) -> str:
    return f'seed {s[1:]}'


def _n_seeds(rd: RunData) -> str:
    return f'{len(rd.seeds)} seed' if len(rd.seeds) > 1 else _seed_label(rd.seeds[0])


def _cm(rows: list[dict], classes: list[int]) -> np.ndarray:
    idx = {g: i for i, g in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for r in rows:
        cm[idx[r['true_grade']], idx[r['pred_grade']]] += 1
    return cm


def _require_benchmark_classes(rd: RunData) -> None:
    if tuple(rd.classes) != bm.CLASSES:
        raise Skip(f'kelas {rd.classes} berbeda dari benchmark {list(bm.CLASSES)}')


def _top_legend(fig, ax, ncol: int, extra: tuple[list, list] | None = None) -> None:
    h, labels = ax.get_legend_handles_labels()
    if extra:
        h, labels = h + extra[0], labels + extra[1]
    fig.legend(h, labels, loc='outside upper center', ncol=ncol)


# ---------------------------------------------------------------- 1. learning curves

_CURVES = (('train_loss', 'Loss pelatihan'), ('val_qwk', 'QWK validasi'), ('val_bacc5', 'BACC validasi'))


def learning_curves(rd: RunData, st: Style) -> Figure:
    hist, best, monitor = {}, {}, 'qwk'
    for s in rd.seeds:
        h_path, t_path = rd.seed_file(s, 'history.csv'), rd.seed_file(s, 'train.json')
        if h_path is None or t_path is None:
            continue
        info = json.loads(t_path.read_text())
        hist[s], best[s], monitor = read_history(h_path), int(info['best_epoch']), info.get('monitor', monitor)
    if not hist:
        raise Skip('history.csv/train.json tidak ditemukan (run ini tidak memuat tahap pelatihan)')
    fig, axes = st.figure(15.5, nrows=len(_CURVES), sharex=True)
    for ax, (key, label), letter in zip(axes, _CURVES, 'abc'):
        for i, s in enumerate(rd.seeds):
            if s not in hist or key not in hist[s]:
                continue
            ep = [e + 1 for e in hist[s]['epoch']]  # shown from 1; history.csv and train.json count from 0
            y = hist[s][key]
            c = SEED_COLORS[i % len(SEED_COLORS)]
            ax.plot(ep, y, color=c, linestyle=SEED_LINES[i % len(SEED_LINES)], linewidth=1.2, label=_seed_label(s))
            ax.plot(best[s] + 1, y[best[s]], 'o', ms=5, color=c, mec='white', mew=1, zorder=5)
        title(ax, letter, label)
        light_grid(ax, 'both')
    axes[-1].set_xlabel('Epoch')
    marker = axes[0].plot([], [], 'o', ms=5, color=TEXT2, mec='white', mew=1)[0]
    _top_legend(fig, axes[0], len(hist) + 1, ([marker], ['epoch terbaik (checkpoint dipakai)']))
    eps = ', '.join(f'{_seed_label(s)}: {best[s] + 1}' for s in rd.seeds if s in best)
    return Figure(
        'kurva_pelatihan',
        fig,
        'Kurva pelatihan model usulan: (a) loss pelatihan, (b) QWK validasi dan (c) BACC validasi per epoch '
        f'untuk {_n_seeds(rd)}. Titik menandai epoch dengan {monitor.upper()} validasi tertinggi, yaitu '
        'checkpoint yang dipakai.',
        [
            f'Epoch terbaik (ditampilkan mulai dari 1; train.json menyimpan indeks mulai dari 0): {eps}.',
            'Loss pelatihan dihitung pada data teraugmentasi dan memuat offset logit adjustment.',
        ],
    )


# ---------------------------------------------------------------- 2-3. confusion matrices


def _draw_cm(ax, st: Style, cm: np.ndarray, classes: list[int], counts: bool) -> Any:
    rows = cm.sum(axis=1, keepdims=True)
    pct = np.divide(100 * cm, rows, out=np.zeros(cm.shape, dtype=float), where=rows > 0)
    im = ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
    k = len(classes)
    for i in range(k):
        for j in range(k):
            txt = st.num(int(cm[i, j]), 0) if counts else st.num(pct[i, j], 1)
            ax.text(j, i, txt, ha='center', va='center', fontsize=6.5, color='white' if pct[i, j] > 55 else TEXT)
    ax.set_xticks(range(k), [str(g) for g in classes])
    ax.set_yticks(range(k), [str(g) for g in classes])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel('Grade prediksi')
    return im


def _cm_colorbar(fig, axes, im) -> None:
    cb = fig.colorbar(im, ax=list(axes), shrink=0.7, pad=0.02, aspect=25)
    cb.set_label('Persentase per baris (%)')
    cb.outline.set_visible(False)


def confusion_matrix(rd: RunData, st: Style) -> Figure:
    _require_benchmark_classes(rd)
    ours = sum(_cm(rd.preds[s], rd.classes) for s in rd.seeds)
    panels = [('ResNet', np.array(bm.CONFUSION['ResNet'])), ('MedMamba', np.array(bm.CONFUSION['MedMamba'])),
              (OURS, ours)]  # fmt: skip
    fig, axes = st.figure(5.6, ncols=3)
    for ax, (name, cm), letter in zip(axes, panels, 'abc'):
        im = _draw_cm(ax, st, cm, rd.classes, counts=False)
        title(ax, letter, name)
    axes[0].set_ylabel('Grade sebenarnya')
    _cm_colorbar(fig, axes, im)
    return Figure(
        'matriks_konfusi',
        fig,
        'Matriks konfusi skoring erosi tulang (BE) pada data uji RAM-H1200 (4.272 sendi), dinormalisasi per '
        'baris (recall per grade): (a) ResNet dan (b) MedMamba dari benchmark, (c) model usulan '
        f'(gabungan {_n_seeds(rd)}).',
        [
            f'Nilai benchmark dari {bm.SOURCE}, Gambar 5 (satu run, seed 2026). Matriks MedMamba mereproduksi '
            'Tabel 4; matriks ResNet sedikit berbeda dari Tabel 4 (ACC 69,66% vs 69,71%, QWK 0,442 vs 0,4408), '
            'jadi perbandingan metrik tetap memakai Tabel 4.',
            'Model usulan: jumlah sel dijumlahkan atas seed lalu dinormalisasi per baris; karena setiap seed '
            'memakai sendi uji yang sama, hasilnya sama dengan rata-rata persentase per seed.',
        ],
    )


def confusion_matrix_per_seed(rd: RunData, st: Style) -> Figure:
    n = len(rd.seeds)
    fig, axes = st.figure(5.6, ncols=n, width_cm=None if n > 1 else 7.0, squeeze=False)
    axes = axes[0]
    for ax, s, letter in zip(axes, rd.seeds, 'abcdefgh'):
        im = _draw_cm(ax, st, _cm(rd.preds[s], rd.classes), rd.classes, counts=True)
        title(ax, letter, _seed_label(s))
    axes[0].set_ylabel('Grade sebenarnya')
    _cm_colorbar(fig, axes, im)
    return Figure(
        'matriks_konfusi_per_seed',
        fig,
        'Matriks konfusi model usulan per seed pada data uji (angka = jumlah sendi; warna = persentase per baris).',
        ['Seed 2026 sama dengan seed protokol benchmark.'] if 's2026' in rd.seeds else [],
    )


# ---------------------------------------------------------------- 4. recall / precision per grade


def _rec_prec(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diag = np.diag(cm).astype(float)
    with _quiet():
        return diag / cm.sum(axis=1), diag / cm.sum(axis=0)


def boot_rec_prec(rd: RunData, n_boot: int, seed: int = 0, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Patient-level bootstrap of the seed-mean recall and precision per grade (same patients for all seeds).

    Returns two arrays [2, k] (lower and upper percentile) for recall and precision.
    """
    ref = rd.preds[rd.seeds[0]]
    k = len(rd.classes)
    idx = {g: i for i, g in enumerate(rd.classes)}
    gt = np.array([idx[r['true_grade']] for r in ref])
    preds = [np.array([idx[r['pred_grade']] for r in rd.preds[s]]) for s in rd.seeds]
    pats = np.array([r['patient'] for r in ref])
    uniq = np.unique(pats)
    members = {p: np.flatnonzero(pats == p) for p in uniq}
    rng = np.random.default_rng(seed)
    rec = np.empty((n_boot, k))
    prec = np.empty((n_boot, k))
    with _quiet():
        for b in range(n_boot):
            sel = np.concatenate([members[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
            per = [_rec_prec(np.bincount(gt[sel] * k + pr[sel], minlength=k * k).reshape(k, k)) for pr in preds]
            rec[b] = np.nanmean([p[0] for p in per], axis=0)
            prec[b] = np.nanmean([p[1] for p in per], axis=0)
        q = (100 * alpha / 2, 100 * (1 - alpha / 2))
        return np.nanpercentile(rec, q, axis=0), np.nanpercentile(prec, q, axis=0)


def per_grade_recall_precision(rd: RunData, st: Style) -> Figure:
    _require_benchmark_classes(rd)
    per_seed = [_rec_prec(_cm(rd.preds[s], rd.classes)) for s in rd.seeds]
    with _quiet():
        mean = [np.nanmean([ps[m] for ps in per_seed], axis=0) for m in (0, 1)]
    if rd.n_boot > 0 and rd.same_joints():
        ci = boot_rec_prec(rd, rd.n_boot)
        err_note = f'Garis galat = 95% CI bootstrap per pasien ({st.num(rd.n_boot, 0)} resampel) dari rata-rata seed.'
    elif len(rd.seeds) > 1:
        with _quiet():
            ci = tuple(np.array([np.nanmin([ps[m] for ps in per_seed], axis=0),
                                 np.nanmax([ps[m] for ps in per_seed], axis=0)]) for m in (0, 1))  # fmt: skip
        err_note = 'Garis galat = rentang nilai antar-seed (min-maks); run ini tanpa bootstrap.'
    else:
        ci = None
        err_note = 'Tanpa garis galat (satu seed, tanpa bootstrap).'
    bench = {m: bm.recall_precision(bm.CONFUSION[m]) for m in bm.MODELS}
    fig, axes = st.figure(6.8, ncols=2, sharey=True)
    x = np.arange(len(rd.classes))
    offs = {'ResNet': -0.24, 'MedMamba': 0.0, OURS: 0.24}
    for m_i, (ax, label, letter) in enumerate(zip(axes, ('Recall', 'Presisi'), 'ab')):
        for name in bm.MODELS:
            s2 = MODEL_STYLE[name]
            ax.plot(x + offs[name], [100 * v for v in bench[name][m_i]], linestyle='none', marker=s2['marker'],
                    ms=5, mfc='white', mec=s2['color'], mew=1.2, label=f'{name} (benchmark)')  # fmt: skip
        sty = MODEL_STYLE[OURS]
        y = 100 * mean[m_i]
        if ci is not None:
            lo, hi = 100 * ci[m_i][0], 100 * ci[m_i][1]
            ax.errorbar(x + offs[OURS], y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt='none',
                        ecolor=sty['color'], elinewidth=1.2, capsize=2)  # fmt: skip
        ax.plot(x + offs[OURS], y, linestyle='none', marker=sty['marker'], ms=5.5, color=sty['color'], mec='white',
                mew=0.8, label=OURS, zorder=5)  # fmt: skip
        ax.set_xticks(x, [str(g) for g in rd.classes])
        ax.set_xlabel('Grade sebenarnya' if m_i == 0 else 'Grade prediksi')
        ax.set_ylim(0, 100)
        light_grid(ax)
        title(ax, letter, label)
    axes[0].set_ylabel('Persentase (%)')
    _top_legend(fig, axes[0], 3)
    gi = rd.classes.index(2)
    return Figure(
        'recall_presisi_per_grade',
        fig,
        f'(a) Recall dan (b) presisi per grade pada data uji: model usulan (rata-rata {_n_seeds(rd)}) '
        'dibandingkan dengan ResNet dan MedMamba dari benchmark.',
        [
            err_note,
            f'Nilai benchmark dihitung dari matriks konfusi {bm.SOURCE}, Gambar 5; hasilnya sama dengan Tabel 25.',
            f'Recall grade 2: model usulan {st.pct(mean[0][gi])}%, ResNet {st.pct(bench["ResNet"][0][gi])}%, '
            f'MedMamba {st.pct(bench["MedMamba"][0][gi])}%.',
        ],
    )


# ---------------------------------------------------------------- 5. reliability diagram


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def reliability_bins(conf: np.ndarray, correct: np.ndarray, n_bins: int):
    """Equal-width bins as in ``calibration_metrics``: (b0, b1], the first bin also holds 0."""
    b = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    acc, cf, n = np.full(n_bins, np.nan), np.full(n_bins, np.nan), np.zeros(n_bins, dtype=int)
    for i in range(n_bins):
        m = b == i
        n[i] = int(m.sum())
        if n[i]:
            acc[i], cf[i] = correct[m].mean(), conf[m].mean()
    return acc, cf, n


def reliability_diagram(rd: RunData, st: Style) -> Figure:
    temps = rd.results['temperature']['per_seed']
    if None in temps.values():
        raise Skip('tanpa temperature (calibrate.method=vector): diagram reliabilitas tidak digambar')
    conf: dict[str, list] = {'before': [], 'after': []}
    correct: dict[str, list] = {'before': [], 'after': []}
    for s in rd.seeds:
        path = rd.seed_file(s, 'test_logits.npz')
        if path is None:
            raise Skip(f'test_logits.npz untuk {s} tidak ditemukan')
        logits, labels, _ = read_test_logits(path)
        for key, t in (('before', 1.0), ('after', float(temps[s]))):
            p = _softmax(logits / t)
            conf[key].append(p.max(axis=1))
            correct[key].append((p.argmax(axis=1) == labels).astype(float))
    cal = rd.results['calibration']
    n_bins = rd.ece_bins
    width = 1 / n_bins
    sty = MODEL_STYLE[OURS]
    fig, axes = st.figure(7.6, ncols=2, sharey=True)
    panels = (
        ('before', 'before_ts', 'Sebelum temperature scaling'),
        ('after', 'after_ts', 'Sesudah temperature scaling'),
    )
    for ax, (key, cal_key, label), letter in zip(axes, panels, 'ab'):
        acc, cf, n = reliability_bins(np.concatenate(conf[key]), np.concatenate(correct[key]), n_bins)
        centers = (np.arange(n_bins) + 0.5) * width
        ok = n > 0
        ax.bar(centers[ok], acc[ok], width=width * 0.9, color=sty['color'], label='Akurasi per bin')
        ax.bar(centers[ok], (cf - acc)[ok], bottom=acc[ok], width=width * 0.9, color='none', edgecolor='#ec4647',
               hatch='////', linewidth=0.6, label='Selisih terhadap keyakinan')  # fmt: skip
        ax.plot([0, 1], [0, 1], linestyle='--', color=REF, linewidth=0.8, label='Kalibrasi sempurna')
        ece = cal[cal_key]['mean']['ece']
        ax.text(0.04, 0.95, f'ECE = {st.num(ece, 3)}', transform=ax.transAxes, va='top', fontsize=8, color=TEXT)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.set_xlabel('Keyakinan (probabilitas tertinggi)')
        light_grid(ax, 'both')
        title(ax, letter, label)
    axes[0].set_ylabel('Akurasi')
    _top_legend(fig, axes[0], 3)
    return Figure(
        'diagram_reliabilitas',
        fig,
        'Diagram reliabilitas model usulan pada data uji (a) sebelum dan (b) sesudah temperature scaling '
        f'(T rata-rata = {st.num(rd.results["temperature"]["mean"], 2)}).',
        [
            f'Bin keyakinan selebar 1/{n_bins}; prediksi {_n_seeds(rd)} digabung untuk diagram. ECE yang tertulis '
            'adalah rata-rata ECE per seed (sama dengan tabel hasil).',
            'T dipilih pada separuh data validasi saja; data uji tidak dipakai untuk kalibrasi.',
        ],
    )


# ---------------------------------------------------------------- 6. conformal prediction


def _group_label(g: list[int]) -> str:
    return '{' + ','.join(str(x) for x in g) + '}'


def _spread(v: list[float]) -> tuple[float, float, float]:
    return statistics.mean(v), min(v), max(v)


def conformal_summary(rd: RunData, st: Style) -> Figure:
    cp = rd.results['conformal']['per_seed']
    sizes = list(range(1, len(rd.classes) + 1))
    dist = np.array([[cp[s]['set_size_distribution'][str(z)] for z in sizes] for s in rd.seeds])
    sty = MODEL_STYLE[OURS]
    multi = len(rd.seeds) > 1
    fig, axes = st.figure(7.0, ncols=2, gridspec_kw={'width_ratios': [1, 1.5]})

    ax = axes[0]
    m = 100 * dist.mean(axis=0)
    top = 100 * dist.max(axis=0)
    ax.bar(sizes, m, width=0.7, color=sty['color'])
    if multi:
        ax.errorbar(sizes, m, yerr=[m - 100 * dist.min(axis=0), top - m], fmt='none', ecolor=TEXT, elinewidth=0.8,
                    capsize=2)  # fmt: skip
    for z, v, t in zip(sizes, m, top):
        ax.text(z, t + 1.5, st.num(v, 1), ha='center', va='bottom', fontsize=7, color=TEXT)
    ax.set_xticks(sizes)
    ax.set_xlabel('Ukuran rentang prediksi (jumlah grade)')
    ax.set_ylabel('Proporsi sendi (%)')
    ax.set_ylim(0, max(top.max() * 1.15, 10))
    light_grid(ax)
    title(ax, 'a', f'Ukuran rentang (rata-rata {st.num(rd.results["conformal"]["mean"]["mean_set_size"], 2)})')

    ax = axes[1]
    bars: list[tuple[str, tuple[float, float, float]]] = [
        (str(g), _spread([cp[s]['coverage_per_grade'][str(g)] for s in rd.seeds])) for g in rd.classes
    ]
    n_grade = len(bars)
    for grp in rd.groups or []:
        if len(grp) < 2:
            continue
        v = []
        for s in rd.seeds:
            rows = [r for r in rd.preds[s] if r['true_grade'] in grp]
            v.append(sum(r['set_lo'] <= r['true_grade'] <= r['set_hi'] for r in rows) / len(rows) if rows else math.nan)
        bars.append(('Grup\n' + _group_label(grp), _spread(v)))
    bars.append(('Semua', _spread([cp[s]['marginal_coverage'] for s in rd.seeds])))
    xs = np.array([*range(n_grade), *(n_grade + 0.4 + i for i in range(len(bars) - n_grade))])
    val = 100 * np.array([b[1][0] for b in bars])
    ax.bar(xs, val, width=0.7, color=[sty['color']] * n_grade + ['#1757ac'] * (len(bars) - n_grade))
    if multi:
        lo, hi = 100 * np.array([b[1][1] for b in bars]), 100 * np.array([b[1][2] for b in bars])
        ax.errorbar(xs, val, yerr=[val - lo, hi - val], fmt='none', ecolor=TEXT, elinewidth=0.8, capsize=2)
    target = 100 * (1 - rd.alpha)
    ax.axhline(target, color=REF, linestyle='--', linewidth=0.8)
    ax.text(1.01, target, f'target\n{st.num(target, 0)}%', transform=ax.get_yaxis_transform(), va='center',
            ha='left', fontsize=7, color=TEXT, clip_on=False)  # fmt: skip
    ax.set_xticks(xs, [b[0] for b in bars])
    ax.set_ylim(0, 108)
    ax.set_ylabel('Cakupan (%)')
    ax.set_xlabel('Grade sebenarnya / grup keparahan')
    light_grid(ax)
    title(ax, 'b', 'Cakupan per grade dan grup')
    notes = [
        f'α = {st.num(rd.alpha, 2)}; rentang prediksi = grade kontigu [lo, hi] dari skor APS dengan ambang per grup '
        '(DGCP), dikalibrasi pada separuh data validasi.'
        if rd.groups
        else f'α = {st.num(rd.alpha, 2)}.',
        f'Proporsi rentang tunggal (singleton): {st.pct(rd.results["conformal"]["mean"]["singleton_share"])}%.',
    ]
    if multi:
        notes.append('Batang = rata-rata seed; garis galat = rentang antar-seed (min-maks).')
    return Figure(
        'prediksi_konformal',
        fig,
        f'Prediksi konformal pada data uji (α = {st.num(rd.alpha, 2)}): (a) distribusi ukuran rentang prediksi dan '
        f'(b) cakupan per grade, per grup keparahan dan keseluruhan, dengan target {st.num(target, 0)}%.',
        notes,
    )


# ---------------------------------------------------------------- 7. forest plot vs benchmark

_FOREST = (('qwk', 'QWK ↑', 1, 3), ('mae_svdh', 'MAE ↓', 1, 3), ('bacc5', 'BACC (%) ↑', 100, 1),
           ('acc', 'ACC (%) ↑', 100, 1), ('w1_acc', 'W1-ACC (%) ↑', 100, 1), ('pn_sen', 'P/N-SEN (%) ↑', 100, 1),
           ('pn_acc', 'P/N-ACC (%) ↑', 100, 1))  # fmt: skip


def forest_vs_benchmark(rd: RunData, st: Style) -> Figure:
    ci = rd.results.get('bootstrap_ci_mean')
    if not ci:
        raise Skip('tidak ada CI bootstrap rata-rata seed (evaluate.n_boot = 0)')
    mean = rd.results['classification']['mean']
    sty = MODEL_STYLE[OURS]
    fig, axes = st.figure(12.5, nrows=len(_FOREST))
    for ax, (key, label, sc, nd) in zip(axes, _FOREST):
        p, lo, hi = mean[key] * sc, ci[key][0] * sc, ci[key][1] * sc
        ax.plot([lo, hi], [0, 0], color=sty['color'], linewidth=1.6)
        ax.plot(p, 0, sty['marker'], ms=6, color=sty['color'], mec='white', mew=0.8, zorder=5, label=f'{OURS} (95% CI)')
        vals = [lo, hi]
        for name in bm.MODELS:
            v = bm.TABLE4[name][key] * sc
            vals.append(v)
            s2 = MODEL_STYLE[name]
            ax.plot(v, 0, s2['marker'], ms=5.5, mfc='white', mec=s2['color'], mew=1.2, zorder=6,
                    label=f'{name} (benchmark)')  # fmt: skip
        span = max(vals) - min(vals)
        ax.set_xlim(min(vals) - 0.1 * span, max(vals) + 0.1 * span)
        ax.text(1.0, 0.98, f'{st.num(p, nd)} [{st.num(lo, nd)}; {st.num(hi, nd)}]', transform=ax.transAxes,
                ha='right', va='top', fontsize=7, color=TEXT)  # fmt: skip
        ax.set_ylim(-0.6, 0.9)
        ax.set_yticks([0], [label])
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        light_grid(ax, 'x')
    _top_legend(fig, axes[0], 3)
    return Figure(
        'forest_vs_benchmark',
        fig,
        f'Metrik benchmark RAM-H1200 pada data uji: rata-rata {_n_seeds(rd)} model usulan dengan 95% CI bootstrap '
        'per pasien, dibandingkan dengan ResNet dan MedMamba dari benchmark (↑ lebih tinggi lebih baik, '
        '↓ lebih rendah lebih baik).',
        [
            f'Nilai benchmark dari {bm.SOURCE}, Tabel 4 (satu run per model); diperlakukan sebagai konstanta karena '
            'paper tidak menyediakan prediksi per pasien.',
            'Setiap metrik memiliki sumbu sendiri; angka di kanan atas = rata-rata [batas bawah; batas atas CI].',
        ],
    )


# ---------------------------------------------------------------- 8. QWK per joint


def per_joint_qwk(rd: RunData, st: Style) -> Figure:
    present = {r['joint'] for r in rd.preds[rd.seeds[0]]}
    if not set(bm.JOINTS) <= present:
        raise Skip('kode sendi run ini tidak sama dengan benchmark')
    q = np.empty((len(rd.seeds), len(bm.JOINTS)))
    for i, s in enumerate(rd.seeds):
        for j, jt in enumerate(bm.JOINTS):
            rows = [r for r in rd.preds[s] if r['joint'] == jt]
            m = classification_metrics([r['true_grade'] for r in rows], [r['pred_grade'] for r in rows], rd.classes)
            q[i, j] = m['qwk']
    mean = q.mean(axis=0)
    y = np.arange(len(bm.JOINTS))[::-1]
    sty = MODEL_STYLE[OURS]
    multi = len(rd.seeds) > 1
    fig, ax = st.figure(12.0)
    if multi:
        ax.hlines(y, q.min(axis=0), q.max(axis=0), color=sty['color'], linewidth=1.4)
    for name in bm.MODELS:
        s2 = MODEL_STYLE[name]
        ax.plot(bm.QWK_PER_JOINT[name], y, linestyle='none', marker=s2['marker'], ms=5, mfc='white',
                mec=s2['color'], mew=1.2, label=f'{name} (benchmark)')  # fmt: skip
    ax.plot(mean, y, linestyle='none', marker=sty['marker'], ms=5.5, color=sty['color'], mec='white', mew=0.8,
            label=OURS + (' (garis = rentang seed)' if multi else ''), zorder=5)  # fmt: skip
    ax.set_yticks(y, list(bm.JOINT_LABELS))
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('QWK')
    light_grid(ax, 'x')
    _top_legend(fig, ax, 3)
    better = int(sum(mean[j] > max(bm.QWK_PER_JOINT[m][j] for m in bm.MODELS) for j in range(len(bm.JOINTS))))
    return Figure(
        'qwk_per_sendi',
        fig,
        f'QWK per sendi pada data uji: model usulan (rata-rata {_n_seeds(rd)}) dibandingkan dengan ResNet dan '
        'MedMamba dari benchmark.',
        [
            f'Nilai benchmark dari {bm.SOURCE}, Tabel 23; nama sendi mengikuti paper.',
            f'Rata-rata seed model usulan lebih tinggi daripada kedua pembanding pada {better} dari {len(bm.JOINTS)} '
            'sendi (tanpa uji signifikansi).',
        ],
    )


# ---------------------------------------------------------------- 9. hand-level total BE


def hand_total_be(rd: RunData, st: Style) -> Figure:
    if not rd.same_joints():
        raise Skip('sendi uji berbeda antar-seed')
    cases = sorted({r['case'] for r in rd.preds[rd.seeds[0]]})
    pos = {c: i for i, c in enumerate(cases)}
    gt = np.zeros(len(cases))
    pred = np.zeros((len(rd.seeds), len(cases)))
    for r in rd.preds[rd.seeds[0]]:
        gt[pos[r['case']]] += r['true_grade']
    for i, s in enumerate(rd.seeds):
        for r in rd.preds[s]:
            pred[i, pos[r['case']]] += r['pred_grade']
    mae = statistics.mean(float(np.abs(p - gt).mean()) for p in pred)
    r_ = statistics.mean(float(np.corrcoef(p, gt)[0, 1]) for p in pred)
    pm = pred.mean(axis=0)
    sty = MODEL_STYLE[OURS]
    fig, ax = st.figure(8.6, width_cm=8.8)
    hi = max(gt.max(), pm.max()) * 1.05 + 1
    ax.plot([0, hi], [0, hi], linestyle='--', color=REF, linewidth=0.8)
    ax.scatter(gt, pm, s=9, color=sty['color'], alpha=0.55, edgecolors='none')
    ax.set_xlim(-1, hi)
    ax.set_ylim(-1, hi)
    ax.set_aspect('equal')
    ax.set_xlabel('Total skor BE sebenarnya per tangan')
    ax.set_ylabel('Total skor BE prediksi per tangan')
    light_grid(ax, 'both')
    lines = [f'{OURS}: MAE {st.num(mae, 3)}; r = {st.num(r_, 3)}']
    lines += [f'{m}: MAE {st.num(bm.HAND_TOTAL_BE[m]["mae"], 3)}; r = {st.num(bm.HAND_TOTAL_BE[m]["pearson_r"], 3)}'
              for m in bm.MODELS]  # fmt: skip
    ax.text(0.03, 0.97, '\n'.join(lines), transform=ax.transAxes, va='top', fontsize=7, color=TEXT,
            bbox={'facecolor': 'white', 'edgecolor': GRID, 'boxstyle': 'round,pad=0.3'})  # fmt: skip
    return Figure(
        'total_be_per_tangan',
        fig,
        f'Total skor erosi (BE) per tangan pada data uji ({st.num(len(cases), 0)} tangan): jumlah grade 16 sendi '
        'hasil prediksi model usulan terhadap nilai sebenarnya. Garis putus-putus = kesesuaian sempurna.',
        [
            f'Titik = rata-rata total prediksi {_n_seeds(rd)}; MAE dan Pearson r = rata-rata nilai per seed.',
            f'Pembanding dari {bm.SOURCE}, Tabel 33 (ROI ground truth, sama seperti di sini).',
        ],
    )


FIGURES = (
    learning_curves,
    confusion_matrix,
    confusion_matrix_per_seed,
    per_grade_recall_precision,
    reliability_diagram,
    conformal_summary,
    forest_vs_benchmark,
    per_joint_qwk,
    hand_total_be,
)
