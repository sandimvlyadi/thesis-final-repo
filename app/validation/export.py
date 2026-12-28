"""Export of the validation database for analysis (protocol: "Variabel yang dicatat", "Privasi").

One zip of CSV files plus ``manifest.json``. Only expert accounts and study hands go in: superadmin trial hands,
demo answers (a separate database anyway) and the practice hand stay out. Experts appear only by pseudonym (A01,
...): names, usernames and password data never leave the database. Dataset labels are not in the database and so
not in the export; the analysis joins them itself.

Files:

- ``experts.csv``: pseudonym, profession, years of experience, SvdH familiarity, consent version and time.
- ``hands.csv``: one row per hand an expert opened: tier, status, start / phase-1 / finish times, free note.
- ``phase1.csv``: one row per expert x joint: blind score (empty = not gradable), confidence, and the model snapshot
  copied when phase 1 was submitted (grade, range, flag, probabilities); empty while the hand is in phase 1.
- ``phase2.csv``: one row per expert x joint of a hand past phase 1: differs, keep / revise, revised score, range
  judgement, CAM rating.
- ``timing_hands.csv``, ``timing_joints.csv``: active and idle time per hand and phase, and active time per joint,
  at the idle thresholds 60, 120 and 300 s (``validation.timing``).
- ``events.csv``: the raw event log of those hands, so the timing can be recomputed with other rules.
- ``contexts.csv``: protocol version, app commit, model run, seed, weights hash and priority digest of each hand.
- ``manifest.json``: what was exported, when, from which versions, the priority tiers, counts, and the SHA-256 of
  every file above.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from validation import timing
from validation.store import Store

FORMAT = 'validation-export-v1'
THRESHOLDS = (60.0, 120.0, 300.0)
STUDY_TIERS = ('P1', 'P2', 'other')
SIMULATED_COMMIT = 'simulasi'  # app_commit of the contexts written by validation.simulate
GRADE_COLUMNS = tuple(f'p{g}' for g in range(6))


def iso(ts: float | None) -> str:
    return '' if ts is None else datetime.fromtimestamp(ts, UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def _csv(header: list[str], rows: list[list]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(header)
    for r in rows:
        w.writerow(['' if v is None else v for v in r])
    return buf.getvalue().encode('utf-8')


def _joint_key(joints: tuple[str, ...] | None):
    order = {j: i for i, j in enumerate(joints or ())}
    return lambda j: (order.get(j, len(order)), j)


def build(
    store: Store,
    priority_doc: dict | None = None,
    extra: dict | None = None,
    joints: tuple[str, ...] | None = None,
    now: float | None = None,
) -> dict[str, bytes]:
    """The export as ``{file name: bytes}``, ``manifest.json`` included. ``extra`` goes into the manifest as is
    (e.g. the commit of the exporting app, the practice digest)."""
    jkey = _joint_key(joints)
    experts = [u for u in store.users() if u['role'] == 'expert']
    pseudo = {u['id']: u['pseudonym'] for u in experts}
    excluded = Counter()
    for u in store.users():
        for h in store.hands(u['id']):
            if u['role'] != 'expert':
                excluded[f'{u["role"]}_hands'] += 1
            elif h['tier'] not in STUDY_TIERS:
                excluded[f'{h["tier"]}_hands'] += 1

    expert_rows, hand_rows, p1_rows, p2_rows, th_rows, tj_rows, ev_rows = [], [], [], [], [], [], []
    hands: list[dict] = []
    for u in experts:
        prof = store.profile(u['id'])
        expert_rows.append(
            [
                u['pseudonym'],
                prof and prof['profession'],
                prof and prof['years_experience'],
                prof and prof['svdh_familiarity'],
                prof and prof['consent_version'],
                iso(prof and prof['consent_at']),
                u['active'],
            ]
        )
        for h in store.hands(u['id']):
            if h['tier'] not in STUDY_TIERS:
                continue
            hands.append(h)
    hands.sort(key=lambda h: (pseudo[h['user_id']], h['started_at'], h['id']))

    for h in hands:
        e, hid = pseudo[h['user_id']], h['id']
        hand_rows.append([
            e, hid, h['case_name'], h['patient'], h['visit'], h['side'], h['tier'], h['status'], h['context_id'],
            iso(h['started_at']), iso(h['phase1_submitted_at']), iso(h['finished_at']), h['note'],
        ])  # fmt: skip
        head = [e, hid, h['case_name'], h['patient'], h['tier'], h['status']]
        p1, p2 = store.phase1(hid), store.phase2(hid)
        for j in sorted(set(p1) | set(p2), key=jkey):
            s, m = p1.get(j), p2.get(j)
            probs = [m['model_probs'].get(g) if m else None for g in range(6)]
            p1_rows.append([
                *head, j,
                s and s['score'], s['ungradable'] if s else None, s and s['confidence'], iso(s and s['updated_at']),
                m and m['model_grade'], m and m['range_lo'], m and m['range_hi'], m and m['flag'],
                json.dumps(m['model_set']) if m else None, *probs,
            ])  # fmt: skip
            if m:
                p2_rows.append([
                    *head, j, m['blind_score'], m['model_grade'], m['differs'], m['decision'], m['revised_score'],
                    m['range_ok'], m['cam_rating'], iso(m['updated_at']),
                ])  # fmt: skip
        events = store.events(hand_id=hid)
        for phase in (1, 2):
            for th in THRESHOLDS:
                t = timing.phase_time(events, hid, phase, th)
                if not t.n_signals:
                    continue
                th_rows.append([
                    *head, phase, th, round(t.total, 3), round(t.active, 3), round(t.idle, 3), t.idle_episodes,
                    t.sessions, t.n_signals, round(t.guide, 3),
                ])  # fmt: skip
                for j, sec in sorted(timing.joint_times(events, hid, phase, th).items(), key=lambda kv: jkey(kv[0])):
                    tj_rows.append([*head, phase, th, j, round(sec, 3)])
        for ev in events:
            ev_rows.append([
                e, hid, ev['phase'], ev['joint'], ev['kind'],
                json.dumps(ev['payload'], sort_keys=True) if ev['payload'] is not None else None,
                ev['session'], ev['client_ts'], ev['server_ts'],
            ])  # fmt: skip

    ctx_ids = sorted({h['context_id'] for h in hands})
    contexts = [store.context(i) for i in ctx_ids]
    ctx_rows = [
        [c['id'], c['protocol_version'], c['app_commit'], c['model_run'], c['model_seed'], c['weights_sha256'],
         c['priority_digest'], iso(c['created_at'])]
        for c in contexts
    ]  # fmt: skip

    hand_head = ['expert', 'hand_id', 'case', 'patient', 'tier', 'hand_status']
    files = {
        'experts.csv': _csv(
            ['expert', 'profession', 'years_experience', 'svdh_familiarity', 'consent_version', 'consent_at', 'active'],
            expert_rows,
        ),
        'hands.csv': _csv(
            [
                'expert',
                'hand_id',
                'case',
                'patient',
                'visit',
                'side',
                'tier',
                'status',
                'context_id',
                'started_at',
                'phase1_submitted_at',
                'finished_at',
                'note',
            ],
            hand_rows,
        ),
        'phase1.csv': _csv(
            [
                *hand_head,
                'joint',
                'score',
                'ungradable',
                'confidence',
                'updated_at',
                'model_grade',
                'range_lo',
                'range_hi',
                'flag',
                'model_set',
                *GRADE_COLUMNS,
            ],
            p1_rows,
        ),
        'phase2.csv': _csv(
            [
                *hand_head,
                'joint',
                'blind_score',
                'model_grade',
                'differs',
                'decision',
                'revised_score',
                'range_ok',
                'cam_rating',
                'updated_at',
            ],
            p2_rows,
        ),
        'timing_hands.csv': _csv(
            [
                *hand_head,
                'phase',
                'threshold_s',
                'total_s',
                'active_s',
                'idle_s',
                'idle_episodes',
                'sessions',
                'n_signals',
                'guide_s',
            ],
            th_rows,
        ),
        'timing_joints.csv': _csv([*hand_head, 'phase', 'threshold_s', 'joint', 'active_s'], tj_rows),
        'events.csv': _csv(
            ['expert', 'hand_id', 'phase', 'joint', 'kind', 'payload', 'session', 'client_ts', 'server_ts'], ev_rows
        ),
        'contexts.csv': _csv(
            [
                'context_id',
                'protocol_version',
                'app_commit',
                'model_run',
                'model_seed',
                'weights_sha256',
                'priority_digest',
                'created_at',
            ],
            ctx_rows,
        ),
    }
    tiers = {}
    if priority_doc is not None:
        for t in ('P1', 'P2'):
            tiers[t] = {e['patient']: list(e['cases']) for e in priority_doc['entries'] if e['tier'] == t}
    status = Counter((h['tier'], h['status']) for h in hands)
    manifest = {
        'format': FORMAT,
        'exported_at': iso(store.clock() if now is None else now),
        'simulated': any(c['app_commit'] == SIMULATED_COMMIT for c in contexts),
        'protocol_versions': sorted({c['protocol_version'] for c in contexts}),
        'app_commits': sorted({c['app_commit'] for c in contexts}),
        'models': sorted(
            {(c['model_run'], c['model_seed'], c['weights_sha256']) for c in contexts},
        ),
        'priority_digests': sorted({c['priority_digest'] for c in contexts}),
        'priority_digest_given': priority_doc['digest'] if priority_doc else None,
        'priority_tiers': tiers,
        'thresholds_s': list(THRESHOLDS),
        'counts': {
            'experts': len(experts),
            'hands': len(hands),
            'hands_by_tier_status': {f'{t}/{s}': n for (t, s), n in sorted(status.items())},
            'phase1_rows': len(p1_rows),
            'phase2_rows': len(p2_rows),
            'events': len(ev_rows),
        },
        'excluded': dict(sorted(excluded.items())),
        'extra': extra or {},
    }
    manifest['models'] = [{'run': r, 'seed': s, 'weights_sha256': w} for r, s, w in manifest['models']]
    manifest['files'] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files['manifest.json'] = (json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    return files


def to_zip(files: dict[str, bytes]) -> bytes:
    """A zip with fixed member times, so the same export gives the same bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return buf.getvalue()


def read_zip(path: str | Path) -> dict[str, bytes]:
    """The files of an export (the zip, or a folder it was unpacked into), after checking every hash against the
    manifest."""
    if Path(path).is_dir():
        files = {f.name: f.read_bytes() for f in sorted(Path(path).iterdir()) if f.is_file()}
    else:
        with zipfile.ZipFile(path) as z:
            files = {n: z.read(n) for n in z.namelist()}
    manifest = json.loads(files['manifest.json'])
    if manifest.get('format') != FORMAT:
        raise ValueError(f'{path}: format {manifest.get("format")!r}, expected {FORMAT!r}')
    for name, digest in manifest['files'].items():
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError(f'{path}: {name} does not match its hash in manifest.json')
    return files


def file_name(ts: float, simulated: bool = False) -> str:
    stamp = datetime.fromtimestamp(ts).strftime('%Y%m%d_%H%M')
    return f'validasi_ekspor_{"simulasi_" if simulated else ""}{stamp}.zip'
