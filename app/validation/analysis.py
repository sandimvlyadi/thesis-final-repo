"""Analysis of an expert-validation export (protocol: "Rencana analisis").

Rules (protocol, plus the choices agreed on 2026-12-12):

- Blind scores count once phase 1 of the hand is submitted (status ``phase2`` or ``done``): they are locked then.
  Phase-2 answers count only for finished hands (``done``).
- Grades 3, 4 and 5 are merged into one level (scale ``merged``, levels 0-3); five separate grades (scale ``raw``,
  0-5) is a sensitivity analysis.
- "Not gradable" joints are left out and counted.
- Expert consensus of a joint = median of the blind scores of the experts who graded it; with an even number of
  scores, the lower middle value, so the consensus is always a grade an expert gave.
- Primary analysis: Priority-1 joints, experts with at least one P1 hand past phase 1. Krippendorff's alpha
  (ordinal), mean pairwise QWK between experts, mean QWK between the model and each expert, and their difference
  D = model-expert - expert-expert. The model is within the range of inter-expert variation when the lower end of
  the 95% CI of D is above -margin.
- 95% CI: percentile bootstrap, 2,000 draws. Priority 1 is a single patient, so the primary analysis resamples
  joints (a limitation: joints of one patient are not independent). A per-patient bootstrap is added over the
  patients (P1 and P2) whose hands every one of those experts scored, when there are at least ``MIN_PATIENTS``.
- Exploratory: the same statistics over every joint that two or more experts graded, whatever its tier. Used when
  Priority 1 is incomplete, and reported as exploratory.
- Secondary analyses 1-6 are reported apart for P1 and for the other hands (P2 and other).
- Single reader (added 2026-12-29, after the data was in; RUNBOOK section 13): each expert against the dataset label
  and the model on P1 joints, D = QWK(model, expert) - QWK(label, expert), joint bootstrap, descriptive only.

Dataset labels enter only here, from the dataset files; the export never holds them.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

SEED = 20261212
N_BOOT = 2000
MARGIN = 0.10
THRESHOLD = 120.0
MIN_PATIENTS = 5
SCALES = {'merged': 4, 'raw': 6}
LOCKED = ('phase2', 'done')
GROUPS = {'P1': ('P1',), 'luar_P1': ('P2', 'other')}


# ------------------------------------------------------------------ metrics


def to_scale(g, scale: str):
    """Grade(s) on the analysis scale: ``merged`` maps 3, 4 and 5 to 3."""
    return np.minimum(g, 3) if scale == 'merged' else g


def qwk(a, b, k: int, w=None) -> float:
    """Quadratic weighted kappa of integer ratings 0..k-1, optionally with a weight per item (bootstrap counts).
    NaN when it is undefined (no items, or no spread to agree on)."""
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    w = np.ones(len(a)) if w is None else np.asarray(w, dtype=np.float64)
    n = w.sum()
    if len(a) == 0 or n <= 0:
        return math.nan
    cm = np.bincount(a * k + b, weights=w, minlength=k * k).reshape(k, k)
    idx = np.arange(k)
    weight = (idx[:, None] - idx[None, :]) ** 2
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    den = (weight * expected).sum()
    return math.nan if den <= 1e-12 else float(1.0 - (weight * cm).sum() / den)


def unit_counts(r: np.ndarray, k: int) -> np.ndarray:
    """[U, k]: how many raters gave each value to each unit (``r`` is [U, raters] with NaN for missing)."""
    out = np.zeros((r.shape[0], k))
    for c in range(k):
        out[:, c] = (r == c).sum(1)
    return out


def ordinal_delta(n_c: np.ndarray) -> np.ndarray:
    """Krippendorff's ordinal metric: delta^2(c, k) = (sum_{g=c..k} n_g - (n_c + n_k) / 2)^2."""
    k = len(n_c)
    cum = np.concatenate([[0.0], np.cumsum(n_c)])
    d = np.zeros((k, k))
    for c in range(k):
        for e in range(c, k):
            d[c, e] = d[e, c] = (cum[e + 1] - cum[c] - (n_c[c] + n_c[e]) / 2) ** 2
    return d


def kripp_alpha(counts: np.ndarray, w=None, metric: str = 'ordinal') -> float:
    """Krippendorff's alpha from per-unit value counts [U, k]; ``w`` weights units (bootstrap counts). Units with
    fewer than two values are not pairable and drop out. ``metric``: ordinal, interval or nominal."""
    counts = np.asarray(counts, dtype=np.float64)
    w = np.ones(len(counts)) if w is None else np.asarray(w, dtype=np.float64)
    m = counts.sum(1)
    keep = m >= 2
    counts, m, w = counts[keep], m[keep], w[keep]
    if len(counts) == 0:
        return math.nan
    k = counts.shape[1]
    o = np.einsum('u,uc,ue->ce', w / (m - 1), counts, counts) - np.diag((w / (m - 1)) @ counts)
    n_c = o.sum(1)
    n = n_c.sum()
    if n <= 1:
        return math.nan
    idx = np.arange(k)
    if metric == 'ordinal':
        d = ordinal_delta(n_c)
    elif metric == 'interval':
        d = (idx[:, None] - idx[None, :]) ** 2.0
    elif metric == 'nominal':
        d = (idx[:, None] != idx[None, :]).astype(float)
    else:
        raise ValueError(metric)
    de = (np.outer(n_c, n_c) * d).sum()
    return math.nan if de <= 1e-12 else float(1.0 - (n - 1) * (o * d).sum() / de)


def lower_median(values) -> int | None:
    """The median, taking the lower middle value for an even count; None for no values."""
    v = sorted(int(x) for x in values)
    return v[(len(v) - 1) // 2] if v else None


def balanced_accuracy(ref, pred, k: int) -> float:
    """Mean recall over the reference classes present."""
    ref, pred = np.asarray(ref), np.asarray(pred)
    recalls = [float(np.mean(pred[ref == c] == c)) for c in range(k) if (ref == c).any()]
    return float(np.mean(recalls)) if recalls else math.nan


def ci(values, level: float = 0.95) -> list[float | None]:
    v = np.asarray([x for x in values if not math.isnan(x)])
    if len(v) == 0:
        return [None, None]
    lo, hi = np.percentile(v, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return [float(lo), float(hi)]


def median_iqr(values) -> dict:
    v = np.asarray([x for x in values if x is not None and not math.isnan(x)], dtype=float)
    if len(v) == 0:
        return {'n': 0, 'median': None, 'q1': None, 'q3': None}
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {'n': len(v), 'median': float(med), 'q1': float(q1), 'q3': float(q3)}


# ------------------------------------------------------------------ data


@dataclass
class Data:
    manifest: dict
    experts: pd.DataFrame
    hands: pd.DataFrame
    phase1: pd.DataFrame  # with ``label`` joined
    phase2: pd.DataFrame
    timing_hands: pd.DataFrame
    timing_joints: pd.DataFrame


def load(files: dict[str, bytes], labels: dict[tuple[str, str], int]) -> Data:
    """The export's tables, with the dataset label of every joint joined to phase 1."""

    def table(name: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(files[name]), keep_default_na=True)

    p1 = table('phase1.csv')
    p1['label'] = [labels.get((c, j)) for c, j in zip(p1['case'], p1['joint'], strict=True)]
    return Data(
        manifest=json.loads(files['manifest.json']),
        experts=table('experts.csv'),
        hands=table('hands.csv'),
        phase1=p1,
        phase2=table('phase2.csv'),
        timing_hands=table('timing_hands.csv'),
        timing_joints=table('timing_joints.csv'),
    )


def locked(d: Data) -> pd.DataFrame:
    """Blind scores of hands past phase 1 (score NaN = not gradable)."""
    return d.phase1[d.phase1['hand_status'].isin(LOCKED)].copy()


@dataclass
class Ratings:
    units: list[tuple[str, str]]  # (case, joint)
    patients: np.ndarray  # [U]
    experts: list[str]
    r: np.ndarray  # [U, E] blind grade 0-5, NaN = not graded or not gradable
    model: np.ndarray  # [U] model grade


def ratings(blind: pd.DataFrame, experts: list[str] | None = None, min_raters: int = 1) -> Ratings:
    """Units x experts matrix of gradable blind scores; units with at least ``min_raters`` scores."""
    g = blind[blind['ungradable'] != 1]
    experts = sorted(g['expert'].unique()) if experts is None else experts
    g = g[g['expert'].isin(experts)]
    piv = g.pivot_table(index=['case', 'joint'], columns='expert', values='score', aggfunc='first')
    piv = piv.reindex(columns=experts)
    piv = piv[piv.notna().sum(1) >= min_raters]
    first = g.drop_duplicates(['case', 'joint']).set_index(['case', 'joint'])
    units = list(piv.index)
    return Ratings(
        units=units,
        patients=np.array([first.loc[u, 'patient'] for u in units], dtype=object),
        experts=list(experts),
        r=piv.to_numpy(dtype=float),
        model=np.array([first.loc[u, 'model_grade'] for u in units], dtype=float),
    )


def agreement(rt: Ratings, scale: str, w=None) -> dict:
    """Alpha, pairwise expert QWK, model-expert QWK and their difference, with unit weights ``w``."""
    k = SCALES[scale]
    u = len(rt.units)
    w = np.ones(u) if w is None else w
    r = np.where(np.isnan(rt.r), np.nan, to_scale(np.nan_to_num(rt.r), scale))
    m = to_scale(rt.model.astype(np.int64), scale)
    alpha = kripp_alpha(unit_counts(r, k), w)
    pairs = {}
    for i, j in combinations(range(len(rt.experts)), 2):
        mask = ~np.isnan(r[:, i]) & ~np.isnan(r[:, j])
        pairs[f'{rt.experts[i]}-{rt.experts[j]}'] = qwk(r[mask, i], r[mask, j], k, w[mask]) if mask.any() else math.nan
    model = {}
    for i, e in enumerate(rt.experts):
        mask = ~np.isnan(r[:, i])
        model[e] = qwk(m[mask], r[mask, i], k, w[mask]) if mask.any() else math.nan
    pv = [v for v in pairs.values() if not math.isnan(v)]
    mv = [v for v in model.values() if not math.isnan(v)]
    pair_mean = float(np.mean(pv)) if pv else math.nan
    model_mean = float(np.mean(mv)) if mv else math.nan
    return {
        'alpha': alpha,
        'qwk_expert_expert': pair_mean,
        'qwk_model_expert': model_mean,
        'diff': model_mean - pair_mean,
        'pairs': pairs,
        'model_per_expert': model,
    }


def bootstrap(rt: Ratings, scale: str, unit: str, n_boot: int, seed: int) -> dict:
    """Percentile 95% CIs of the four statistics, resampling joints or patients."""
    rng = np.random.default_rng(seed)
    u = len(rt.units)
    if unit == 'patient':
        ids, cluster = np.unique(rt.patients, return_inverse=True)
    draws = {'alpha': [], 'qwk_expert_expert': [], 'qwk_model_expert': [], 'diff': []}
    for _ in range(n_boot):
        if unit == 'patient':
            w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[cluster].astype(float)
        else:
            w = np.bincount(rng.integers(0, u, u), minlength=u).astype(float)
        a = agreement(rt, scale, w)
        for key in draws:
            draws[key].append(a[key])
    return {key: ci(v) for key, v in draws.items()}


def agreement_block(rt: Ratings, scale: str, unit: str, n_boot: int, seed: int, margin: float) -> dict:
    point = agreement(rt, scale)
    cis = bootstrap(rt, scale, unit, n_boot, seed) if n_boot else {}
    lo = cis.get('diff', [None])[0]
    return {
        'scale': scale,
        'bootstrap_unit': unit,
        'n_units': len(rt.units),
        'n_units_all_experts': int((~np.isnan(rt.r)).all(1).sum()),
        'n_patients': len(set(rt.patients)),
        'experts': rt.experts,
        **point,
        'ci': cis,
        'margin': margin,
        'within_margin': None if lo is None else bool(lo > -margin),
    }


# ------------------------------------------------------------------ analyses


def priority_cases(d: Data, tier: str) -> list[str]:
    """The hands of a priority tier, from the priority list in the manifest."""
    return sorted(c for cs in d.manifest.get('priority_tiers', {}).get(tier, {}).values() for c in cs)


def primary(d: Data, n_boot: int, seed: int, margin: float) -> dict:
    blind = locked(d)
    p1 = blind[blind['tier'] == 'P1']
    experts = sorted(p1['expert'].unique())
    p1_cases = priority_cases(d, 'P1') or sorted(p1['case'].unique())
    complete = sorted(e for e in experts if set(p1_cases) <= set(p1.loc[p1['expert'] == e, 'case']))
    out = {
        'p1_hands': len(p1_cases),
        'experts': experts,
        'experts_complete': complete,
        'ungradable': {e: int(((p1['expert'] == e) & (p1['ungradable'] == 1)).sum()) for e in experts},
    }
    if len(experts) < 2:
        return out | {'status': 'not_enough_experts'}
    rt = ratings(p1, experts)
    out['status'] = 'ok'
    out['merged'] = agreement_block(rt, 'merged', 'joint', n_boot, seed, margin)
    out['raw'] = agreement_block(rt, 'raw', 'joint', n_boot, seed, margin)
    out['per_patient'] = per_patient(d, blind, experts, n_boot, seed, margin)
    return out


def per_patient(d: Data, blind: pd.DataFrame, experts: list[str], n_boot: int, seed: int, margin: float) -> dict:
    """Patients of P1 and P2 whose every priority hand each of ``experts`` has past phase 1."""
    by_patient = {
        **d.manifest.get('priority_tiers', {}).get('P1', {}),
        **d.manifest.get('priority_tiers', {}).get('P2', {}),
    }
    if not by_patient:
        return {'status': 'no_priority_list'}
    shared = [
        p
        for p, cs in sorted(by_patient.items())
        if all(set(cs) <= set(blind.loc[blind['expert'] == e, 'case']) for e in experts)
    ]
    out = {'patients': shared, 'n_patients': len(shared), 'min_patients': MIN_PATIENTS}
    if len(shared) < MIN_PATIENTS:
        return out | {'status': 'too_few_patients'}
    rt = ratings(blind[blind['patient'].isin(shared)], experts)
    return out | {'status': 'ok', 'merged': agreement_block(rt, 'merged', 'patient', n_boot, seed, margin)}


def exploratory(d: Data, n_boot: int, seed: int, margin: float) -> dict:
    """Every joint graded by two or more experts, any tier."""
    blind = locked(d)
    rt = ratings(blind, None, min_raters=2)
    if len(rt.units) == 0:
        return {'status': 'no_overlap'}
    used = [e for i, e in enumerate(rt.experts) if (~np.isnan(rt.r[:, i])).any()]
    rt = ratings(blind, used, min_raters=2)
    tiers = blind.drop_duplicates(['case', 'joint']).set_index(['case', 'joint'])['tier']
    by_tier = pd.Series([tiers[u] for u in rt.units]).value_counts().to_dict()
    return {
        'status': 'ok',
        'units_by_tier': by_tier,
        'merged': agreement_block(rt, 'merged', 'joint', n_boot, seed, margin),
    }


# QWK of the independent radiologist against the benchmark consensus, whole BE test split (4,272 joints), five
# grades (RAM-H1200, App. C.8, Table 10): a reference for one reader against the label, not a target.
REF_READER_QWK = 0.7334
# Grades of the dataset labels and of the model's classes (SvdH erosion without grade 4).
DATASET_GRADES = (0, 1, 2, 3, 5)


def _triangle(e, lab, m, k: int, w=None) -> dict:
    me, le = qwk(m, e, k, w), qwk(lab, e, k, w)
    return {'qwk_model_label': qwk(m, lab, k, w), 'qwk_label_expert': le, 'qwk_model_expert': me, 'diff': me - le}


def single_reader(d: Data, n_boot: int, seed: int, tiers: tuple[str, ...] = ('P1',)) -> dict:
    """Each expert as one independent reader, against the dataset label and the model (descriptive).

    Added on 2026-12-29, after the data of the only expert was in (RUNBOOK section 13). With one expert there is no
    inter-expert variation, so the dataset label (a consensus of at least two readers, verified by a radiologist)
    takes the place of the second reader: D = QWK(model, expert) - QWK(label, expert). CIs resample joints. No
    margin and no equivalence claim: a case study.
    """
    blind = locked(d)
    g = blind[blind['tier'].isin(tiers) & (blind['ungradable'] != 1) & blind['score'].notna() & blind['label'].notna()]
    out = {'tiers': list(tiers), 'ref_reader_qwk_raw': REF_READER_QWK, 'experts': {}}
    for x, h in g.groupby('expert', sort=True):
        e, lab, m = (h[c].astype(int).to_numpy() for c in ('score', 'label', 'model_grade'))
        blk = {
            'n_joints': len(h), 'n_hands': int(h['case'].nunique()), 'n_patients': int(h['patient'].nunique()),
            'mean': {'expert': float(e.mean()), 'label': float(lab.mean()), 'model': float(m.mean())},
            'expert_vs_label': {'higher': int((e > lab).sum()), 'lower': int((e < lab).sum()),
                                'same': int((e == lab).sum())},
            'mae': {'model_label': float(np.abs(m - lab).mean()), 'label_expert': float(np.abs(lab - e).mean()),
                    'model_expert': float(np.abs(m - e).mean())},
            'exact': {'model_label': float(np.mean(m == lab)), 'label_expert': float(np.mean(lab == e)),
                      'model_expert': float(np.mean(m == e))},
            'grades_not_in_dataset': {str(v): int((e == v).sum()) for v in sorted(set(e) - set(DATASET_GRADES))},
        }  # fmt: skip
        for scale, k in SCALES.items():
            es, ls, ms = to_scale(e, scale), to_scale(lab, scale), to_scale(m, scale)
            point = _triangle(es, ls, ms, k)
            draws = {key: [] for key in point}
            rng = np.random.default_rng(seed)
            for _ in range(n_boot):
                w = np.bincount(rng.integers(0, len(e), len(e)), minlength=len(e)).astype(float)
                for key, v in _triangle(es, ls, ms, k, w).items():
                    draws[key].append(v)
            blk[scale] = {**point, 'ci': {key: ci(v) for key, v in draws.items()} if n_boot else {}}
        blk['per_hand'] = {
            case: _triangle(*(to_scale(hh[c].astype(int).to_numpy(), 'merged') for c in ('score', 'label',
                                                                                        'model_grade')), 4)
            for case, hh in h.groupby('case', sort=True)
        }  # fmt: skip
        out['experts'][x] = blk
    out['status'] = 'ok' if out['experts'] else 'no_joints'
    return out


def joint_table(d: Data) -> pd.DataFrame:
    """One row per expert and joint past phase 1: blind score, label, model and range, the phase-2 answer (finished
    hands) and the active time per phase at the main idle threshold."""
    b = locked(d)
    if b.empty:
        return pd.DataFrame()
    keys = ['expert', 'hand_id', 'joint']
    b = b.merge(d.hands[['expert', 'hand_id', 'side']], on=['expert', 'hand_id'], how='left')
    p2 = d.phase2[d.phase2['hand_status'] == 'done'][[*keys, 'decision', 'revised_score', 'range_ok', 'cam_rating']]
    b = b.merge(p2.assign(phase2=True), on=keys, how='left')
    tj = d.timing_joints[d.timing_joints['threshold_s'] == THRESHOLD]
    for ph in (1, 2):
        t = tj[tj['phase'] == ph][[*keys, 'active_s']].rename(columns={'active_s': f'active_s_phase{ph}'})
        b = b.merge(t, on=keys, how='left')
    graded = b['score'].notna()
    b['in_range'] = ((b['range_lo'] <= b['score']) & (b['score'] <= b['range_hi'])).where(graded)
    done = b['phase2'].eq(True)
    b['final_score'] = b['revised_score'].where(b['decision'] == 'revise', b['score']).where(done)
    cols = ['expert', 'case', 'patient', 'side', 'tier', 'hand_status', 'joint', 'score', 'ungradable', 'confidence',
            'label', 'model_grade', 'range_lo', 'range_hi', 'flag', 'in_range', 'decision', 'revised_score',
            'final_score', 'range_ok', 'cam_rating', 'active_s_phase1', 'active_s_phase2']  # fmt: skip
    return b[cols].reset_index(drop=True)


def consensus(d: Data) -> pd.DataFrame:
    """One row per joint past phase 1 with at least one gradable blind score."""
    blind = locked(d)
    rows = []
    for (case, joint), g in blind.groupby(['case', 'joint'], sort=True):
        scores = g.loc[g['ungradable'] != 1, 'score'].dropna()
        c = lower_median(scores)
        first = g.iloc[0]
        rows.append({
            'case': case, 'joint': joint, 'patient': first['patient'], 'tier': first['tier'],
            'n_graded': len(scores), 'n_ungradable': int((g['ungradable'] == 1).sum()), 'consensus': c,
            'label': first['label'], 'model_grade': first['model_grade'], 'range_lo': first['range_lo'],
            'range_hi': first['range_hi'], 'flag': first['flag'],
        })  # fmt: skip
    df = pd.DataFrame(rows)
    return df if df.empty else df[df['consensus'].notna()].reset_index(drop=True)


def _pct(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def label_vs_consensus(c: pd.DataFrame) -> dict:
    if c.empty:  # no hand past phase 1 yet: the frame has no columns either
        return {'n': 0}
    c = c[c['label'].notna()]
    if c.empty:
        return {'n': 0}
    ref = to_scale(c['consensus'].astype(int).to_numpy(), 'merged')
    lab = to_scale(c['label'].astype(int).to_numpy(), 'merged')
    return {
        'n': len(c),
        'median_raters': float(c['n_graded'].median()),
        'qwk': qwk(ref, lab, 4),
        'bacc4': balanced_accuracy(ref, lab, 4),
        'exact': float(np.mean(ref == lab)),
        'exact_raw': float(np.mean(c['consensus'].astype(int) == c['label'].astype(int))),
    }


def coverage(c: pd.DataFrame) -> dict:
    if c.empty:
        return {'n': 0}
    cons = c['consensus'].astype(int)
    merged = (to_scale(c['range_lo'], 'merged') <= to_scale(cons, 'merged')) & (
        to_scale(cons, 'merged') <= to_scale(c['range_hi'], 'merged')
    )
    raw = (c['range_lo'] <= cons) & (cons <= c['range_hi'])
    out = {}
    for name, sel in (('all', c.index == c.index), ('blue', c['flag'] == 'blue'), ('yellow', c['flag'] == 'yellow')):
        n = int(sel.sum())
        out[name] = {'n': n, 'coverage': _pct(int(merged[sel].sum()), n), 'coverage_raw': _pct(int(raw[sel].sum()), n)}
    return out


def triage(d: Data, c: pd.DataFrame, tiers: tuple[str, ...]) -> dict:
    if c.empty:
        return {'n': 0}
    blue = c[c['flag'] == 'blue']
    cons_m = to_scale(blue['consensus'].astype(int), 'merged')
    model_m = to_scale(blue['model_grade'].astype(int), 'merged')
    tj = d.timing_joints
    tj = tj[(tj['phase'] == 1) & (tj['threshold_s'] == THRESHOLD) & tj['tier'].isin(tiers)]
    tj = tj[tj['hand_status'].isin(LOCKED)]
    flags = locked(d)[['expert', 'hand_id', 'joint', 'flag']]
    tj = tj.merge(flags, on=['expert', 'hand_id', 'joint'], how='left')
    total = float(tj['active_s'].sum())
    return {
        'n': len(c),
        'blue': len(blue),
        'blue_share': _pct(len(blue), len(c)),
        'phase1_time_on_blue': None if total == 0 else float(tj.loc[tj['flag'] == 'blue', 'active_s'].sum()) / total,
        'blue_model_differs': int((cons_m != model_m).sum()),
        'blue_model_differs_share': _pct(int((cons_m != model_m).sum()), len(blue)),
        'blue_missed_ge2': int(((blue['consensus'] >= 2) & (blue['model_grade'] < 2)).sum()),
        'blue_missed_ge2_share': _pct(int(((blue['consensus'] >= 2) & (blue['model_grade'] < 2)).sum()), len(blue)),
    }


def revisions(d: Data, c: pd.DataFrame, tiers: tuple[str, ...]) -> dict:
    p2 = d.phase2[(d.phase2['hand_status'] == 'done') & d.phase2['tier'].isin(tiers)].copy()
    if p2.empty:
        return {'n': 0}
    rev = p2[p2['decision'] == 'revise']
    graded = rev[rev['blind_score'].notna()]
    d0 = (graded['blind_score'] - graded['model_grade']).abs()
    d1 = (graded['revised_score'] - graded['model_grade']).abs()
    out = {
        'n': len(p2),
        'differs': int((p2['differs'] == 1).sum()),
        'revised': len(rev),
        'revised_of_differs': _pct(int(((p2['differs'] == 1) & (p2['decision'] == 'revise')).sum()),
                                   int((p2['differs'] == 1).sum())),
        'revised_of_all': _pct(len(rev), len(p2)),
        'toward_model': int((d1 < d0).sum()),
        'away_from_model': int((d1 > d0).sum()),
        'same_distance': int((d1 == d0).sum()),
        'from_ungradable': int(rev['blind_score'].isna().sum()),
    }  # fmt: skip
    g = p2[p2['blind_score'].notna()].copy()
    g['final'] = np.where(g['decision'] == 'revise', g['revised_score'], g['blind_score'])
    lab = d.phase1[['expert', 'hand_id', 'joint', 'label']]
    g = g.merge(lab, on=['expert', 'hand_id', 'joint'], how='left')
    g = g.merge(c[['case', 'joint', 'consensus']], on=['case', 'joint'], how='left')
    for ref in ('consensus', 'label'):
        h = g[g[ref].notna()]
        if h.empty:
            out[f'vs_{ref}'] = {'n': 0}
            continue
        r = to_scale(h[ref].astype(int).to_numpy(), 'merged')
        b = to_scale(h['blind_score'].astype(int).to_numpy(), 'merged')
        f = to_scale(h['final'].astype(int).to_numpy(), 'merged')
        out[f'vs_{ref}'] = {
            'n': len(h),
            'qwk_blind': qwk(r, b, 4),
            'qwk_final': qwk(r, f, 4),
            'exact_blind': float(np.mean(r == b)),
            'exact_final': float(np.mean(r == f)),
        }
    return out


def cam(d: Data, tiers: tuple[str, ...]) -> dict:
    p2 = d.phase2[(d.phase2['hand_status'] == 'done') & d.phase2['tier'].isin(tiers) & d.phase2['cam_rating'].notna()]
    out = {}
    for name, sel in (('differs', p2['differs'] == 1), ('other', p2['differs'] != 1)):
        v = p2.loc[sel, 'cam_rating'].astype(int)
        out[name] = {'n': len(v), 'counts': {str(i): int((v == i).sum()) for i in range(1, 6)},
                     'median': float(v.median()) if len(v) else None}  # fmt: skip
    return out


def times(d: Data, tiers: tuple[str, ...]) -> dict:
    th = d.timing_hands[(d.timing_hands['hand_status'] == 'done') & d.timing_hands['tier'].isin(tiers)]
    tj = d.timing_joints[(d.timing_joints['hand_status'] == 'done') & d.timing_joints['tier'].isin(tiers)]
    out = {}
    for t in sorted(set(th['threshold_s']) | set(tj['threshold_s'])):
        out[f'{t:g}'] = {
            f'phase{p}': {
                'hand_min': median_iqr(th.loc[(th['threshold_s'] == t) & (th['phase'] == p), 'active_s'] / 60),
                'joint_s': median_iqr(tj.loc[(tj['threshold_s'] == t) & (tj['phase'] == p), 'active_s']),
            }
            for p in (1, 2)
        }
    return out


def per_expert(d: Data) -> pd.DataFrame:
    blind = locked(d)
    rows = []
    for _, e in d.experts.iterrows():
        x = e['expert']
        h = d.hands[d.hands['expert'] == x]
        b = blind[(blind['expert'] == x) & (blind['ungradable'] != 1)]
        others = blind[(blind['expert'] != x) & (blind['ungradable'] != 1)]
        shared = b.merge(others[['case', 'joint', 'expert', 'score']], on=['case', 'joint'], suffixes=('', '_o'))
        pair = [
            qwk(to_scale(g['score'].astype(int), 'merged'), to_scale(g['score_o'].astype(int), 'merged'), 4)
            for _, g in shared.groupby('expert_o')
        ]
        pair = [v for v in pair if not math.isnan(v)]
        lab = b[b['label'].notna()]
        rows.append({
            'expert': x, 'profession': e['profession'], 'years_experience': e['years_experience'],
            'svdh_familiarity': e['svdh_familiarity'],
            'done_P1': int(((h['tier'] == 'P1') & (h['status'] == 'done')).sum()),
            'done_P2': int(((h['tier'] == 'P2') & (h['status'] == 'done')).sum()),
            'done_other': int(((h['tier'] == 'other') & (h['status'] == 'done')).sum()),
            'unfinished': int((h['status'] != 'done').sum()),
            'joints_locked': int((blind['expert'] == x).sum()),
            'ungradable': int(((blind['expert'] == x) & (blind['ungradable'] == 1)).sum()),
            'qwk_model': qwk(to_scale(b['model_grade'].astype(int), 'merged'),
                             to_scale(b['score'].astype(int), 'merged'), 4) if len(b) else math.nan,
            'qwk_label': qwk(to_scale(lab['label'].astype(int), 'merged'),
                             to_scale(lab['score'].astype(int), 'merged'), 4) if len(lab) else math.nan,
            'qwk_other_experts': float(np.mean(pair)) if pair else math.nan,
        })  # fmt: skip
    return pd.DataFrame(rows)


def analyze(d: Data, n_boot: int = N_BOOT, seed: int = SEED, margin: float = MARGIN) -> dict:
    c = consensus(d)
    secondary = {}
    for name, tiers in GROUPS.items():
        cg = c[c['tier'].isin(tiers)] if not c.empty else c
        secondary[name] = {
            'label_vs_consensus': label_vs_consensus(cg),
            'coverage': coverage(cg),
            'triage': triage(d, cg, tiers),
            'revisions': revisions(d, c, tiers),
            'cam': cam(d, tiers),
            'time': times(d, tiers),
        }
    return {
        'manifest': d.manifest,
        'settings': {'n_boot': n_boot, 'seed': seed, 'margin': margin, 'threshold_s': THRESHOLD},
        'n_experts': len(d.experts),
        'hands': {f'{t}/{s}': int(n) for (t, s), n in d.hands.groupby(['tier', 'status']).size().items()},
        'primary': primary(d, n_boot, seed, margin),
        'exploratory': exploratory(d, n_boot, seed, margin),
        'single_reader': single_reader(d, n_boot, seed),
        'secondary': secondary,
        'per_expert': per_expert(d).to_dict('records'),
        'consensus_table': c,
        'joint_table': joint_table(d),
    }


def jsonable(x):
    """Plain JSON values: NaN -> None, numpy scalars -> Python, DataFrames dropped (written as CSV)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not isinstance(v, pd.DataFrame)}
    if isinstance(x, list | tuple):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and math.isnan(x):
        return None
    return x
