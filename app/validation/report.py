"""Markdown reports of the validation analysis (Indonesian text, ML terms in English, decimal comma)."""

from __future__ import annotations

import math

from text_val import PROFESSIONS

GROUP_NAMES = {'P1': 'Prioritas 1', 'luar_P1': 'Di luar Prioritas 1'}


def num(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '–'
    return f'{x:.{digits}f}'.replace('.', ',').replace('-', '−')


def pct(x, digits: int = 1) -> str:
    return '–' if x is None else num(100 * x, digits) + '%'


def interval(c) -> str:
    if not c or c[0] is None:
        return '–'
    return f'[{num(c[0])}; {num(c[1])}]'


def table(header: list[str], rows: list[list]) -> str:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(' --- ' for _ in header) + '|']
    out += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in rows]
    return '\n'.join(out)


def verdict(block: dict) -> str:
    lo = (block.get('ci') or {}).get('diff', [None])[0]
    if lo is None:
        return 'tidak dapat disimpulkan (IK tidak terhitung)'
    m = num(-block['margin'], 2)
    if block['within_margin']:
        return f'batas bawah IK 95% selisih {num(lo)} > {m}: model berada dalam rentang variasi antar-ahli'
    return f'batas bawah IK 95% selisih {num(lo)} ≤ {m}: belum terbukti berada dalam rentang variasi antar-ahli'


def agreement_table(b: dict) -> str:
    ci = b.get('ci', {})
    rows = [
        ["Krippendorff's α (ordinal)", num(b['alpha']), interval(ci.get('alpha'))],
        ['QWK antar-ahli (rata-rata pasangan)', num(b['qwk_expert_expert']), interval(ci.get('qwk_expert_expert'))],
        ['QWK model–ahli (rata-rata ahli)', num(b['qwk_model_expert']), interval(ci.get('qwk_model_expert'))],
        ['Selisih D = model–ahli − antar-ahli', num(b['diff']), interval(ci.get('diff'))],
    ]
    return table(['Statistik', 'Nilai', 'IK 95%'], rows)


def _units(b: dict) -> str:
    unit = 'pasien' if b['bootstrap_unit'] == 'patient' else 'sendi'
    return (
        f'{b["n_units"]} sendi ({b["n_units_all_experts"]} dinilai semua ahli), {b["n_patients"]} pasien, '
        f'{len(b["experts"])} ahli ({", ".join(b["experts"])}). Bootstrap per {unit}.'
    )


def primary_md(p: dict) -> list[str]:
    out = ['## Analisis utama: Prioritas 1', '']
    if p['status'] != 'ok':
        out += [
            f'**Belum dapat dihitung.** Analisis utama butuh sedikitnya 2 ahli yang sudah mengirim fase 1 tangan '
            f'Prioritas 1. Saat ini: {len(p["experts"])} ahli'
            + (f' ({", ".join(p["experts"])})' if p['experts'] else '')
            + '. Lihat analisis eksploratif di bawah.',
            '',
        ]
        return out
    m = p['merged']
    complete = ', '.join(p['experts_complete']) or 'belum ada'
    out += [
        f'{_units(m)} Ahli yang sudah mengirim fase 1 kedua tangan Prioritas 1: {complete}. Grade 3–5 digabung.',
        '',
        agreement_table(m),
        '',
        f'**Kesimpulan (margin {num(m["margin"], 2)}):** {verdict(m)}.',
        '',
        'Prioritas 1 hanya satu pasien, jadi bootstrap mengambil ulang sendi, bukan pasien. Sendi dalam satu pasien '
        'tidak saling bebas, sehingga IK ini cenderung terlalu sempit (keterbatasan).',
        '',
        table(['Pasangan ahli', 'QWK'], [[k, num(v)] for k, v in m['pairs'].items()]),
        '',
        table(['Ahli', 'QWK model–ahli', 'Tidak dapat dinilai (P1)'],
              [[e, num(v), p['ungradable'].get(e, 0)] for e, v in m['model_per_expert'].items()]),
        '',
        '### Sensitivitas: lima grade terpisah',
        '',
        agreement_table(p['raw']),
        '',
        f'Kesimpulan: {verdict(p["raw"])}.',
        '',
        '### Sensitivitas: bootstrap per pasien (Prioritas 1 dan 2)',
        '',
    ]  # fmt: skip
    pp = p['per_patient']
    if pp['status'] == 'ok':
        out += [_units(pp['merged']), '', agreement_table(pp['merged']), '', f'Kesimpulan: {verdict(pp["merged"])}.']
    elif pp['status'] == 'too_few_patients':
        out += [
            f'Tidak dihitung: hanya {pp["n_patients"]} pasien yang semua tangannya dinilai oleh semua ahli di atas '
            f'(minimal {pp["min_patients"]}).'
        ]
    else:
        out += ['Tidak dihitung: ekspor tidak memuat daftar prioritas.']
    return [*out, '']


def exploratory_md(x: dict) -> list[str]:
    out = ['## Analisis eksploratif: semua sendi yang dinilai ≥ 2 ahli', '']
    if x['status'] != 'ok':
        return [*out, 'Belum ada sendi yang dinilai oleh dua ahli atau lebih.', '']
    b = x['merged']
    tiers = ', '.join(f'{k}: {v}' for k, v in sorted(x['units_by_tier'].items()))
    return [
        *out,
        'Bukan analisis utama: tangan di luar Prioritas 1 dipilih sendiri oleh ahli, dan tiap pasangan ahli bisa '
        'menilai sendi yang berbeda.',
        '',
        f'{_units(b)} Sendi per tingkat: {tiers}.',
        '',
        agreement_table(b),
        '',
        f'Gambaran (margin {num(b["margin"], 2)}): {verdict(b)}.',
        '',
    ]


def single_reader_md(s: dict) -> list[str]:
    out = ['## Analisis satu pembaca terhadap label dataset (deskriptif)', '']
    if s['status'] != 'ok':
        return [*out, 'Belum ada sendi Prioritas 1 yang terkunci dengan label dataset.', '']
    out += [
        'Ditambahkan 2026-12-29 setelah data terkumpul (RUNBOOK bagian 13), jadi bersifat deskriptif, bukan uji. '
        'Tiap ahli dibandingkan dengan label dataset (konsensus ≥ 2 pembaca, diverifikasi radiolog) dan dengan model '
        'pada sendi Prioritas 1. D = QWK model–ahli − QWK label–ahli. Bootstrap per sendi; sendi satu pasien tidak '
        'saling bebas, jadi IK cenderung terlalu sempit. Tanpa margin: tidak ada klaim kesetaraan.',
        '',
        f'Acuan: radiolog independen terhadap konsensus di paper benchmark (RAM-H1200, App. C.8), QWK '
        f'{num(s["ref_reader_qwk_raw"])} pada lima grade, 4.272 sendi test.',
        '',
    ]
    names = {'qwk_model_label': 'QWK model–label', 'qwk_label_expert': 'QWK label–ahli',
             'qwk_model_expert': 'QWK model–ahli', 'diff': 'D = model–ahli − label–ahli'}  # fmt: skip
    pairs = {'model_label': 'Model–label', 'label_expert': 'Label–ahli', 'model_expert': 'Model–ahli'}
    for x, b in s['experts'].items():

        def cell(scale: str, key: str, b=b) -> str:
            return f'{num(b[scale][key])} {interval(b[scale]["ci"].get(key))}'

        extra = b['grades_not_in_dataset']
        means = (
            f'Rata-rata grade: ahli {num(b["mean"]["expert"], 2)}, label {num(b["mean"]["label"], 2)}, model '
            f'{num(b["mean"]["model"], 2)}. Ahli lebih tinggi dari label di {b["expert_vs_label"]["higher"]} sendi, '
            f'lebih rendah di {b["expert_vs_label"]["lower"]}, sama di {b["expert_vs_label"]["same"]}.'
        )
        if extra:
            means += (
                ' Grade ahli yang tidak ada di label dataset maupun kelas model: '
                + ', '.join(f'grade {g} ({n} sendi)' for g, n in extra.items())
                + '.'
            )
        out += [
            f'### {x}: {b["n_joints"]} sendi, {b["n_hands"]} tangan, {b["n_patients"]} pasien',
            '',
            table(['Statistik', 'Grade 3–5 digabung [IK 95%]', 'Lima grade [IK 95%]'],
                  [[names[k], cell('merged', k), cell('raw', k)] for k in names]),
            '',
            table(['Pasangan', 'MAE (grade)', 'Sesuai persis'],
                  [[v, num(b['mae'][k]), pct(b['exact'][k])] for k, v in pairs.items()]),
            '',
            means,
            '',
            table(['Tangan', 'QWK model–label', 'QWK label–ahli', 'QWK model–ahli', 'D'],
                  [[c, num(t['qwk_model_label']), num(t['qwk_label_expert']), num(t['qwk_model_expert']),
                    num(t['diff'])] for c, t in b['per_hand'].items()]),
            '',
            'Per tangan: grade 3–5 digabung, tanpa IK.',
            '',
        ]  # fmt: skip
    return out


def _two(rows: list[tuple[str, callable]], sec: dict) -> str:
    groups = list(GROUP_NAMES)
    return table(['', *GROUP_NAMES.values()], [[name, *(f(sec[g]) for g in groups)] for name, f in rows])


def secondary_md(sec: dict) -> list[str]:
    lv = lambda k, fmt=num: lambda g: fmt(g['label_vs_consensus'].get(k))
    cov = lambda part, k='coverage': (
        lambda g: (
            f'{pct(g["coverage"][part][k])} (n = {g["coverage"][part]["n"]})' if g['coverage'].get('n', 1) else '–'
        )
    )
    tr = lambda k, fmt=pct: lambda g: fmt(g['triage'].get(k))
    rv = lambda k, fmt=str: lambda g: fmt(g['revisions'].get(k)) if g['revisions'].get('n') else '–'

    def agree(ref: str, k: str):
        return lambda g: num(g['revisions'].get(f'vs_{ref}', {}).get(k)) if g['revisions'].get('n') else '–'

    def cam_counts(part: str):
        def f(g):
            c = g['cam'][part]
            return ' · '.join(f'{i}: {c["counts"][str(i)]}' for i in range(1, 6)) + f' (median {num(c["median"], 1)})'

        return f

    def time(th: str, phase: int, k: str, unit: str):
        def f(g):
            v = g['time'].get(th, {}).get(f'phase{phase}', {}).get(k)
            if not v or not v['n']:
                return '–'
            d = 1 if unit == 'menit' else 0
            return f'{num(v["median"], d)} ({num(v["q1"], d)}–{num(v["q3"], d)}) {unit}, n = {v["n"]}'

        return f

    out = [
        '## Analisis sekunder',
        '',
        'Konsensus = median skor buta (nilai tengah bawah bila genap). Grade 3–5 digabung.',
        '',
    ]
    out += ['### 1. Label dataset vs konsensus ahli', '', _two([
        ('Sendi', lv('n', str)), ('Median ahli per sendi', lv('median_raters', lambda x: num(x, 1))),
        ('QWK', lv('qwk')), ('BACC4 (acuan: konsensus)', lv('bacc4')), ('Sesuai persis', lv('exact', pct)),
        ('Sesuai persis (lima grade)', lv('exact_raw', pct)),
    ], sec), '']  # fmt: skip
    out += ['### 2. Coverage rentang konformal terhadap konsensus', '', _two([
        ('Semua sendi', cov('all')), ('Biru', cov('blue')), ('Kuning', cov('yellow')),
        ('Semua sendi (lima grade)', cov('all', 'coverage_raw')),
    ], sec), '']  # fmt: skip
    out += ['### 3. Triase', '', _two([
        ('Sendi biru', lambda g: f'{g["triage"].get("blue", "–")} dari {g["triage"].get("n", 0)}'),
        ('Proporsi biru (beban yang bisa dihemat)', tr('blue_share')),
        ('Waktu aktif fase 1 di sendi biru', tr('phase1_time_on_blue')),
        ('Biru, grade model ≠ konsensus', tr('blue_model_differs_share')),
        ('Biru, konsensus ≥ 2 tetapi model < 2', lambda g: (
            f'{g["triage"].get("blue_missed_ge2", "–")} ({pct(g["triage"].get("blue_missed_ge2_share"))})')),
    ], sec), '']  # fmt: skip
    out += ['### 4. Revisi setelah melihat model', '', _two([
        ('Sendi di tangan selesai', rv('n')), ('Berbeda dari model', rv('differs')), ('Direvisi', rv('revised')),
        ('Direvisi, dari yang berbeda', rv('revised_of_differs', pct)),
        ('Arah: mendekati / menjauhi / sama jauh', lambda g: (
            f'{g["revisions"]["toward_model"]} / {g["revisions"]["away_from_model"]} / '
            f'{g["revisions"]["same_distance"]}' if g['revisions'].get('n') else '–')),
        ('QWK vs konsensus: buta → akhir', lambda g: f'{agree("consensus", "qwk_blind")(g)} → '
                                                     f'{agree("consensus", "qwk_final")(g)}'),
        ('QWK vs label: buta → akhir', lambda g: f'{agree("label", "qwk_blind")(g)} → '
                                                 f'{agree("label", "qwk_final")(g)}'),
    ], sec), '', 'Konsensus dibentuk dari skor buta, jadi skor buta ahli ikut di dalamnya.', '']  # fmt: skip
    out += ['### 5. Penilaian CAM (1–5)', '', _two([
        ('Sendi berbeda dari model', cam_counts('differs')), ('Sendi lain (opsional)', cam_counts('other')),
    ], sec), '']  # fmt: skip
    rows = []
    for th in ('120', '60', '300'):
        for ph in (1, 2):
            rows.append((f'Per tangan, fase {ph}, ambang {th} s', time(th, ph, 'hand_min', 'menit')))
    for ph in (1, 2):
        rows.append((f'Per sendi, fase {ph}, ambang 120 s', time('120', ph, 'joint_s', 's')))
    out += ['### 6. Waktu aktif: median (IQR)', '', _two(rows, sec), '']
    return out


def per_expert_md(rows: list[dict]) -> list[str]:
    body = [
        [
            r['expert'], PROFESSIONS.get(r['profession'], r['profession'] or '–'), num(r['years_experience'], 0),
            r['svdh_familiarity'] if r['svdh_familiarity'] is not None else '–',
            f'{r["done_P1"]} / {r["done_P2"]} / {r["done_other"]}', r['unfinished'], r['joints_locked'],
            r['ungradable'], num(r['qwk_model']), num(r['qwk_label']), num(r['qwk_other_experts']),
        ]
        for r in rows
    ]  # fmt: skip
    head = ['Ahli', 'Profesi', 'Tahun', 'SvdH', 'Selesai P1 / P2 / lain', 'Belum selesai', 'Sendi terkunci',
            'Tidak dapat dinilai', 'QWK vs model', 'QWK vs label', 'QWK vs ahli lain']  # fmt: skip
    return ['## Per ahli (deskriptif)', '', table(head, body), '']


def report_md(res: dict, title: str = 'Laporan analisis validasi ahli') -> str:
    m, s = res['manifest'], res['settings']
    out = [f'# {title}', '']
    if m.get('simulated'):
        out += ['> **DATA SIMULASI.** Bukan data studi: skor dibuat dari label dataset dengan noise buatan.', '']
    models = ', '.join(f'{x["run"]} seed {x["seed"]} (bobot {x["weights_sha256"][:16]})' for x in m['models'])
    out += [
        f'Ekspor {m["exported_at"]} · protokol {", ".join(m["protocol_versions"]) or "–"} · '
        f'commit {", ".join(m["app_commits"]) or "–"} · model {models or "–"} · daftar prioritas '
        f'{(m.get("priority_digest_given") or "–")[:16]}.',
        '',
        f'Bootstrap {s["n_boot"]} kali (seed {s["seed"]}), margin {num(s["margin"], 2)}, ambang idle utama '
        f'{s["threshold_s"]:g} s. Skor buta dihitung setelah fase 1 dikirim; jawaban fase 2 hanya dari tangan yang '
        'selesai. Sendi “tidak dapat dinilai” dikeluarkan dan dihitung.',
        '',
        '## Data',
        '',
        f'{res["n_experts"]} akun ahli. Tangan studi per tingkat dan status:',
        '',
        table(['Tingkat/status', 'Tangan'], [[k, v] for k, v in sorted(res['hands'].items())]),
        '',
    ]
    out += primary_md(res['primary'])
    out += exploratory_md(res['exploratory'])
    if 'single_reader' in res:
        out += single_reader_md(res['single_reader'])
    out += secondary_md(res['secondary'])
    out += per_expert_md(res['per_expert'])
    return '\n'.join(out)


def compare_md(results: dict[str, dict], notes: dict[str, str] | None = None) -> str:
    """One table across scenarios (or exports): where the numbers and the conclusion change."""
    names = list(results)

    def row(label: str, f) -> list:
        vals = []
        for n in names:
            try:
                vals.append(f(results[n]))
            except (KeyError, TypeError):
                vals.append('–')
        return [label, *vals]

    def prim(key: str):
        def f(r):
            p = r['primary']
            if p['status'] != 'ok':
                return 'tidak dihitung'
            return f'{num(p["merged"][key])} {interval(p["merged"]["ci"][key])}'

        return f

    def expl(key: str):
        def f(r):
            x = r['exploratory']
            return '–' if x['status'] != 'ok' else f'{num(x["merged"][key])} {interval(x["merged"]["ci"][key])}'

        return f

    def hands(tier: str, status: str = 'done'):
        return lambda r: r['hands'].get(f'{tier}/{status}', 0)

    def unfinished(r):
        return sum(v for k, v in r['hands'].items() if not k.endswith('/done'))

    def per_patient(r):
        p = r['primary']
        if p['status'] != 'ok':
            return 'tidak dihitung'
        pp = p['per_patient']
        if pp['status'] != 'ok':
            return f'tidak dihitung ({pp.get("n_patients", 0)} pasien)'
        return f'{pp["n_patients"]} pasien, D {num(pp["merged"]["diff"])} {interval(pp["merged"]["ci"]["diff"])}'

    def sec(group: str, f):
        return lambda r: f(r['secondary'][group])

    def time(ph: int):
        def f(g):
            v = g['time']['120'][f'phase{ph}']['hand_min']
            return '–' if not v['n'] else f'{num(v["median"], 1)} menit (n = {v["n"]})'

        return f

    rows = [
        row('Akun ahli', lambda r: r['n_experts']),
        row('Ahli dengan fase 1 P1 terkirim', lambda r: len(r['primary']['experts'])),
        row('Ahli dengan kedua tangan P1', lambda r: len(r['primary']['experts_complete'])),
        row('Tangan selesai: P1 / P2 / lainnya', lambda r: f'{hands("P1")(r)} / {hands("P2")(r)} / '
                                                            f'{hands("other")(r)}'),
        row('Tangan belum selesai', unfinished),
        row('**Utama (P1):** sendi', lambda r: r['primary']['merged']['n_units'] if r['primary']['status'] == 'ok'
            else 'tidak dihitung'),
        row("Krippendorff's α [IK 95%]", prim('alpha')),
        row('QWK antar-ahli', prim('qwk_expert_expert')),
        row('QWK model–ahli', prim('qwk_model_expert')),
        row('Selisih D', prim('diff')),
        row('Kesimpulan utama', lambda r: ('dalam rentang' if r['primary']['merged']['within_margin'] else
                                           'belum terbukti') if r['primary']['status'] == 'ok' else 'tidak ada'),
        row('Sensitivitas per pasien', per_patient),
        row('**Eksploratif (≥ 2 ahli):** sendi', lambda r: r['exploratory']['merged']['n_units']
            if r['exploratory']['status'] == 'ok' else 'tidak ada'),
        row('Eksploratif: selisih D', expl('diff')),
        row('Label vs konsensus, QWK: P1', sec('P1', lambda g: num(g['label_vs_consensus'].get('qwk')))),
        row('Label vs konsensus, QWK: luar P1', sec('luar_P1', lambda g: num(g['label_vs_consensus'].get('qwk')))),
        row('Coverage: P1', sec('P1', lambda g: pct(g['coverage']['all']['coverage']) if g['coverage'].get('n', 1)
                                else '–')),
        row('Coverage: luar P1', sec('luar_P1', lambda g: pct(g['coverage']['all']['coverage'])
                                     if g['coverage'].get('n', 1) else '–')),
        row('Revisi dari sendi berbeda: P1', sec('P1', lambda g: pct(g['revisions'].get('revised_of_differs')))),
        row('Revisi dari sendi berbeda: luar P1',
            sec('luar_P1', lambda g: pct(g['revisions'].get('revised_of_differs')))),
        row('Waktu fase 1 per tangan (median): P1', sec('P1', time(1))),
        row('Waktu fase 2 per tangan (median): P1', sec('P1', time(2))),
    ]  # fmt: skip
    out = ['# Perbandingan skenario', '', table(['', *names], rows), '']
    for n, text in (notes or {}).items():
        out += [f'- **{n}:** {text}']
    return '\n'.join(out) + '\n'


def write(res: dict, out_dir, title: str = 'Laporan analisis validasi ahli') -> None:
    """``laporan.md``, ``hasil.json``, ``konsensus.csv``, ``per_ahli.csv`` and ``per_sendi.csv`` in ``out_dir``."""
    import json
    from pathlib import Path

    import pandas as pd

    from validation.analysis import jsonable

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'laporan.md').write_text(report_md(res, title), encoding='utf-8')
    (out / 'hasil.json').write_text(json.dumps(jsonable(res), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    res['consensus_table'].to_csv(out / 'konsensus.csv', index=False)
    pd.DataFrame(res['per_expert']).to_csv(out / 'per_ahli.csv', index=False)
    if 'joint_table' in res:
        res['joint_table'].to_csv(out / 'per_sendi.csv', index=False)
