"""Export and analysis of the expert validation, end to end on simulated data (no dataset needed), plus the
statistics against known values."""

from __future__ import annotations

import io
import json
import math
import zipfile

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from validation import analysis, export, report, simulate
from validation.hands import HandRow
from validation.store import ModelSnapshot, Store

# ------------------------------------------------------------------ statistics


def test_krippendorff_alpha_matches_the_published_example():
    # Krippendorff (2011), "Computing Krippendorff's alpha-reliability": 4 coders, 12 units, values 1-5, missing
    nan = math.nan
    coders = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, nan, nan, nan],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, nan, 3],
        [nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, nan],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, nan],
    ]
    counts = analysis.unit_counts(np.array(coders).T - 1, 5)
    assert analysis.kripp_alpha(counts, metric='nominal') == pytest.approx(0.743, abs=5e-4)
    assert analysis.kripp_alpha(counts, metric='ordinal') == pytest.approx(0.815, abs=5e-4)
    assert analysis.kripp_alpha(counts, metric='interval') == pytest.approx(0.849, abs=5e-4)


def test_alpha_is_one_for_perfect_agreement_and_weights_repeat_units():
    r = np.array([[0, 0], [1, 1], [3, 3], [2, 2]], dtype=float)
    assert analysis.kripp_alpha(analysis.unit_counts(r, 4)) == pytest.approx(1.0)
    r = np.array([[0, 1], [1, 1], [2, 3], [0, 0]], dtype=float)
    w = np.array([2, 1, 3, 0])
    repeated = np.repeat(r, w, axis=0)
    assert analysis.kripp_alpha(analysis.unit_counts(r, 4), w) == pytest.approx(
        analysis.kripp_alpha(analysis.unit_counts(repeated, 4))
    )


def test_qwk_matches_scikit_learn_and_handles_weights():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 80)
    b = np.clip(a + rng.integers(-1, 2, 80), 0, 3)
    assert analysis.qwk(a, b, 4) == pytest.approx(cohen_kappa_score(a, b, weights='quadratic', labels=[0, 1, 2, 3]))
    w = rng.integers(0, 3, 80)
    assert analysis.qwk(a, b, 4, w) == pytest.approx(analysis.qwk(np.repeat(a, w), np.repeat(b, w), 4))
    assert math.isnan(analysis.qwk([1, 1], [1, 1], 4))  # nothing to agree on beyond chance
    assert math.isnan(analysis.qwk([], [], 4))


def test_lower_median_is_a_grade_someone_gave():
    assert analysis.lower_median([2, 0, 3, 1]) == 1
    assert analysis.lower_median([3, 0, 1]) == 1
    assert analysis.lower_median([]) is None


def test_merged_scale_and_balanced_accuracy():
    assert list(analysis.to_scale(np.array([0, 3, 4, 5]), 'merged')) == [0, 3, 3, 3]
    assert analysis.balanced_accuracy([0, 0, 1, 1], [0, 1, 1, 1], 4) == pytest.approx(0.75)


# ------------------------------------------------------------------ simulated study

JOINTS = ('A', 'B', 'C', 'D', 'E', 'F')


def _rows() -> tuple[list[HandRow], HandRow]:
    rows = []
    for rank, (patient, tier) in enumerate(
        [('P01', 'P1')] + [(f'P{i:02d}', 'P2') for i in range(2, 8)] + [('P08', 'other'), ('P09', 'other')], start=1
    ):
        for side in 'LR':
            rows.append(HandRow(rank, tier, f'C_{patient}_{side}', patient, f'C_{patient}', '2020-01-01', side))
    return rows, HandRow(0, 'practice', 'C_PRAC_L', 'PRAC', 'C_PRAC', '2019-01-01', 'L')


def _labels(rows) -> dict:
    rng = np.random.default_rng(1)
    grades = [0, 0, 0, 1, 1, 2, 3, 5]
    return {(r.case, j): int(rng.choice(grades)) for r in rows for j in JOINTS}


def _snapshot(labels):
    def snap(case, joint):
        g = labels.get((case, joint), 0)
        g = {4: 3}.get(g, g)
        lo, hi = (g, g) if sum(map(ord, case + joint)) % 3 == 0 else (max(g - 1, 0), min(g + 1, 5))
        probs = dict.fromkeys((0, 1, 2, 3, 5), 0.1) | {g: 0.6}
        return ModelSnapshot(g, probs, lo, hi, (lo, hi))

    return snap


def _simulate(tmp_path, scenario: str):
    rows, practice = _rows()
    labels = _labels(rows)
    clock = simulate.Clock(0)
    store = Store(tmp_path / f'{scenario}.sqlite', clock=clock)
    doc = {
        'digest': 'd' * 64,
        'entries': [
            {'tier': t, 'patient': p, 'cases': [f'C_{p}_L', f'C_{p}_R']}
            for p, t in {r.patient: r.tier for r in rows}.items()
        ],
    }
    simulate.run(
        store, clock, scenario, rows, practice, JOINTS, labels, {}, _snapshot(labels),
        {'run': 'run', 'seed': 42, 'weights_sha256': 'w' * 64}, doc['digest'], seed=7,
    )  # fmt: skip
    files = export.build(store, doc, {'scenario': scenario}, JOINTS, now=clock.t)
    return store, files, labels


@pytest.fixture(scope='module')
def penuh(tmp_path_factory):
    return _simulate(tmp_path_factory.mktemp('penuh'), 'penuh')


def test_export_holds_only_expert_study_hands_by_pseudonym(penuh):
    store, files, _ = penuh
    manifest = json.loads(files['manifest.json'])
    assert manifest['simulated'] and manifest['excluded'] == {'practice_hands': 4, 'superadmin_hands': 1}
    assert manifest['counts']['hands'] == 4 * 14  # 4 experts x (P1 + P2 hands)
    every = b''.join(files.values()).decode()
    for u in store.users():
        assert u['username'] not in every and u['password_hash'] + ',' not in every
    assert 'C_PRAC_L' not in every
    for name, digest in manifest['files'].items():
        assert digest == export.hashlib.sha256(files[name]).hexdigest()
    assert 'label' not in files['phase1.csv'].decode().splitlines()[0]
    assert manifest['priority_tiers']['P1'] == {'P01': ['C_P01_L', 'C_P01_R']}


def test_zip_round_trip_and_tampering(penuh, tmp_path):
    _, files, _ = penuh
    path = tmp_path / 'e.zip'
    path.write_bytes(export.to_zip(files))
    assert export.to_zip(files) == path.read_bytes()  # same export, same bytes
    assert export.read_zip(path) == files
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for n, data in files.items():
            z.writestr(n, data.replace(b'A01', b'A09') if n == 'phase1.csv' else data)
    path.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match='phase1.csv'):
        export.read_zip(path)


def test_analysis_of_the_full_scenario(penuh, tmp_path):
    _, files, labels = penuh
    res = analysis.analyze(analysis.load(files, labels), n_boot=50)
    p = res['primary']
    assert p['status'] == 'ok' and p['experts'] == ['A01', 'A02', 'A03', 'A04'] == p['experts_complete']
    m = p['merged']
    assert m['n_units'] == 12 and len(m['pairs']) == 6
    assert m['diff'] == pytest.approx(m['qwk_model_expert'] - m['qwk_expert_expert'])
    assert m['ci']['diff'][0] <= m['diff'] <= m['ci']['diff'][1]
    assert m['within_margin'] == (m['ci']['diff'][0] > -0.10)
    assert p['per_patient']['status'] == 'ok' and p['per_patient']['n_patients'] == 7
    assert res['exploratory']['status'] == 'ok'
    sec = res['secondary']
    assert sec['P1']['label_vs_consensus']['n'] == 12
    assert sec['luar_P1']['coverage']['all']['n'] == 72
    assert sec['P1']['revisions']['n'] == 4 * 12
    report.write(res, tmp_path / 'out')
    text = (tmp_path / 'out' / 'laporan.md').read_text()
    assert text.count('DATA SIMULASI') == 1 and 'Analisis utama: Prioritas 1' in text
    json.loads((tmp_path / 'out' / 'hasil.json').read_text())


def test_without_priority_one_the_primary_analysis_is_not_computed(tmp_path):
    _, files, labels = _simulate(tmp_path, 'hanya_p2')
    res = analysis.analyze(analysis.load(files, labels), n_boot=20)
    assert res['primary']['status'] == 'not_enough_experts'
    assert res['exploratory']['status'] == 'ok'  # experts overlap on P2
    assert res['secondary']['P1']['label_vs_consensus'] == {'n': 0}
    assert 'Belum dapat dihitung' in report.report_md(res)


def test_analysis_before_any_hand_is_past_phase_one(tmp_path):
    # the state of a fresh server: an account, no blind score sent yet
    store = Store(tmp_path / 'v.sqlite')
    store.create_user('ahli', 'Ahli', '!', 'expert')
    files = export.build(store, {'digest': 'd' * 64, 'entries': []}, None, JOINTS, now=0)
    res = analysis.analyze(analysis.load(files, {}), n_boot=20)
    assert res['primary']['status'] == 'not_enough_experts'
    assert res['secondary']['P1']['label_vs_consensus'] == {'n': 0}
    report.write(res, tmp_path / 'out')
    assert 'Belum dapat dihitung' in (tmp_path / 'out' / 'laporan.md').read_text()


def test_mixed_scenario_and_comparison(tmp_path, penuh):
    _, files, labels = _simulate(tmp_path, 'campuran')
    manifest = json.loads(files['manifest.json'])
    assert manifest['counts']['experts'] == 5  # one expert did only the practice hand
    res = analysis.analyze(analysis.load(files, labels), n_boot=20)
    p = res['primary']
    assert len(p['experts']) == 3 and len(p['experts_complete']) == 2  # one stopped halfway, one skipped P1
    full = analysis.analyze(analysis.load(penuh[1], penuh[2]), n_boot=20)
    table = report.compare_md({'penuh': full, 'campuran': res})
    assert '| Ahli dengan kedua tangan P1 | 4 | 2 |' in table


def test_simulation_needs_an_empty_database(penuh):
    store, _, labels = penuh
    rows, practice = _rows()
    with pytest.raises(ValueError, match='not empty'):
        simulate.run(store, simulate.Clock(0), 'penuh', rows, practice, JOINTS, labels, {}, _snapshot(labels),
                     {'run': 'r', 'seed': 1, 'weights_sha256': 'w'}, 'd', 1)  # fmt: skip
