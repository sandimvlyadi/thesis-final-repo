"""Simulated expert data, to see what the export and the analysis give when experts fill in more or less of the list.

Never for the study: the data goes into its own database, and its context carries the app commit ``simulasi``, so
the export marks it ``simulated`` and the analysis report says so on top.

Everything goes through ``Store`` as the expert page would call it (open hand, open joint, score, submit, review,
finish, heartbeats, hidden tab), with a simulated clock, so the store's rules, the timing and the export all run as
for real data.

Rater model: each joint has one "true" grade shared by all experts: the dataset label, moved one grade up or down
for 12% of joints (labels are not a gold standard). Each expert's grade is that true grade, moved one grade with
probability ``error`` (two grades in 15% of those moves), up or down with the expert's own ``bias``; a 5 is
sometimes graded 4. A joint is
not gradable with probability 2%. In phase 2, a joint whose blind score differs from the model is revised with
probability ``revise`` (to the model's grade in 70% of revisions, one step toward it otherwise). These numbers are
made up: they only give the analysis something with the right shape.

Scenarios (``SCENARIOS``):

- ``penuh``: every expert finishes all Priority 1 and Priority 2 hands.
- ``hanya_p1``: every expert finishes Priority 1 only.
- ``hanya_p2``: every expert finishes Priority 2 only; nobody opens Priority 1.
- ``campuran``: random: some experts finish Priority 1, one stops halfway, one skips it; random parts of Priority 2
  and of the other hands, some hands left unfinished, and one expert who did only the practice hand.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from validation.export import SIMULATED_COMMIT
from validation.hands import HandRow
from validation.store import ModelSnapshot, Store

SCENARIOS = ('penuh', 'hanya_p1', 'hanya_p2', 'campuran')
START = 1_802_052_000.0  # 2027-02-08 09:00 Asia/Jakarta (02:00 UTC): a made-up study period


@dataclass(frozen=True)
class SimExpert:
    username: str
    profession: str
    years: float
    familiarity: int
    error: float
    bias: float  # probability that a move goes up (0.5 = no bias)
    revise: float


EXPERTS = (
    SimExpert('sim_radiografer', 'radiografer', 6, 3, 0.30, 0.45, 0.40),
    SimExpert('sim_radiolog', 'radiolog', 12, 4, 0.22, 0.55, 0.25),
    SimExpert('sim_reumatolog', 'reumatolog', 9, 5, 0.18, 0.60, 0.20),
    SimExpert('sim_radiolog2', 'radiolog', 3, 2, 0.35, 0.40, 0.45),
)
PRACTICE_ONLY = SimExpert('sim_lainnya', 'lainnya', 2, 1, 0.3, 0.5, 0.5)


def _key(text: str) -> int:
    return zlib.crc32(text.encode())


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


@dataclass
class Plan:
    """What one simulated expert does: hands in order, each with the state it is left in."""

    expert: SimExpert
    hands: list[tuple[HandRow, str]]  # state: 'done', 'phase2' (submitted, not finished), 'phase1' (half scored)


def plans(scenario: str, rows: list[HandRow], seed: int) -> list[Plan]:
    rng = np.random.default_rng(seed)
    p1 = [r for r in rows if r.tier == 'P1']
    p2 = [r for r in rows if r.tier == 'P2']
    other = [r for r in rows if r.tier == 'other']
    if scenario == 'penuh':
        return [Plan(e, [(r, 'done') for r in p1 + p2]) for e in EXPERTS]
    if scenario == 'hanya_p1':
        return [Plan(e, [(r, 'done') for r in p1]) for e in EXPERTS]
    if scenario == 'hanya_p2':
        return [Plan(e, [(r, 'done') for r in p2]) for e in EXPERTS]
    if scenario != 'campuran':
        raise ValueError(f'unknown scenario {scenario!r}')
    p2_patients = sorted({r.patient for r in p2}, key=lambda p: next(r.rank for r in p2 if r.patient == p))
    other_patients = sorted({r.patient for r in other})
    p1_states = ['all', 'all', 'half', 'none']
    rng.shuffle(p1_states)
    out = []
    for e, p1_state in zip(EXPERTS, p1_states, strict=True):
        hands: list[tuple[HandRow, str]] = []
        if p1_state == 'all':
            hands += [(r, 'done') for r in p1]
        elif p1_state == 'half':
            hands += [(p1[0], 'done'), (p1[1], 'phase1')]
        n = int(rng.integers(2, len(p2_patients) + 1))
        chosen = sorted(rng.choice(len(p2_patients), n, replace=False))  # experts mostly follow the list order
        for i in chosen:
            for r in (r for r in p2 if r.patient == p2_patients[i]):
                hands.append((r, 'done'))
        for i in rng.choice(len(other_patients), int(rng.integers(0, 3)), replace=False):
            hands += [(r, 'done') for r in other if r.patient == other_patients[i]][:2]
        if rng.random() < 0.6 and hands:  # left the last hand unfinished
            r, _ = hands[-1]
            hands[-1] = (r, str(rng.choice(['phase1', 'phase2'])))
        out.append(Plan(e, hands))
    out.append(Plan(PRACTICE_ONLY, []))
    return out


class Simulator:
    def __init__(
        self,
        store: Store,
        clock: Clock,
        joints: tuple[str, ...],
        labels: dict[tuple[str, str], int],
        snapshot: Callable[[str, str], ModelSnapshot],
        context_id: int,
        seed: int,
    ):
        self.db, self.clock, self.joints, self.labels = store, clock, joints, labels
        self.snapshot, self.ctx = snapshot, context_id
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.session = ''

    # ---------------------------------------------------------------- time

    def _new_session(self) -> None:
        self.session = f'sim{int(self.rng.integers(1 << 40)):010x}'

    def _work(self, uid: int, hid: int, phase: int, seconds: float) -> None:
        """Active work: a heartbeat every 15 s while the time passes."""
        end = self.clock.t + seconds
        while self.clock.t + 15 < end:
            self.clock.t += 15
            self.db.log(uid, 'heartbeat', hid, phase, session=self.session)
        self.clock.t = end

    def _maybe_break(self, uid: int, hid: int, phase: int) -> None:
        """Now and then a silent pause of 1-5 minutes with the tab open (idle at the 60 s and 120 s thresholds, not
        at 300 s), the tab hidden for a few minutes, or the expert leaving until another day."""
        x = self.rng.random()
        if x < 0.03:
            self.clock.t += float(self.rng.uniform(70, 280))
            self.db.log(uid, 'heartbeat', hid, phase, session=self.session)
        elif x < 0.045:
            self.db.log(uid, 'hidden', hid, phase, session=self.session)
            self.clock.t += float(self.rng.uniform(180, 1200))
            self.db.log(uid, 'shown', hid, phase, session=self.session)
        elif x < 0.05:
            self.clock.t += float(self.rng.uniform(4, 20) * 3600)
            self._new_session()
            self.db.start_hand(uid, *self._hand_args, session=self.session)

    def _seconds(self, median: float) -> float:
        return float(median * self.rng.lognormal(0, 0.55))

    # ---------------------------------------------------------------- rater

    def truth(self, case: str, joint: str, label: int) -> int:
        """The joint's true grade, the same for every expert and every scenario."""
        rng = np.random.default_rng([self.seed, _key(case), _key(joint)])
        g = label
        if rng.random() < 0.12:
            g = label + (1 if label == 0 or rng.random() < 0.5 else -1)
        return min(g, 5)

    def grade(self, e: SimExpert, label: int) -> int | None:
        if self.rng.random() < 0.02:
            return None
        g = label
        if label == 5 and self.rng.random() < 0.25:
            g = 4
        elif self.rng.random() < e.error:
            step = 2 if self.rng.random() < 0.15 else 1
            g = label + (step if self.rng.random() < e.bias else -step)
        return int(min(max(g, 0), 5))

    # ---------------------------------------------------------------- one expert

    def expert(self, e: SimExpert, practice: HandRow, practice_labels: dict, plan: Plan, start: float) -> None:
        self.clock.t = start
        uid = self.db.create_user(e.username, e.username, '!', 'expert')
        self.db.login_result(uid, True, 5, 900)
        self.db.save_profile(uid, e.profession, e.years, e.familiarity, 'draf-0', bool(self.rng.random() < 0.5))
        self._new_session()
        self.hand(e, uid, practice, 'done', practice_labels, tour=True)
        for row, state in plan.hands:
            self.clock.t += float(self.rng.uniform(20, 90))
            self.hand(e, uid, row, state, self.labels)

    def hand(self, e: SimExpert, uid: int, row: HandRow, state: str, labels: dict, tour: bool = False) -> None:
        # the same expert answers the same hand the same way in every scenario: only the choice of hands differs
        self.rng = np.random.default_rng([self.seed, _key(e.username), _key(row.case)])
        self._hand_args = (row.case, row.patient, row.visit, row.side, row.tier, self.ctx)
        hid = self.db.start_hand(uid, *self._hand_args, session=self.session)
        if tour:
            self.db.log(uid, 'tour_start', hid, 1, payload={'run': 1}, session=self.session)
            self.clock.t += float(self.rng.uniform(40, 120))
            self.db.log(uid, 'tour_end', hid, 1, payload={'done': True}, session=self.session)
        joints = list(self.joints)
        stop = len(joints) // 2 if state == 'phase1' else len(joints)
        for j in joints[:stop]:
            self.db.log(uid, 'open_joint', hid, 1, j, session=self.session)
            self._work(uid, hid, 1, self._seconds(7))
            label = labels.get((row.case, j))
            g = self.grade(e, self.truth(row.case, j, label if label is not None else self.snapshot(row.case, j).grade))
            conf = str(self.rng.choice(['rendah', 'sedang', 'tinggi', ''], p=[0.15, 0.35, 0.3, 0.2])) or None
            self.db.set_phase1(hid, j, g, g is None, conf, session=self.session)
            self._maybe_break(uid, hid, 1)
        if state == 'phase1':
            return
        snaps = {j: self.snapshot(row.case, j) for j in joints}
        self.clock.t += float(self.rng.uniform(3, 10))
        self.db.submit_phase1(hid, joints, snaps, session=self.session)
        reviews = self.db.phase2(hid)
        todo = [j for j in joints if reviews[j]['differs'] == 1 or self.rng.random() < 0.15]
        if state == 'phase2':
            todo = todo[: len(todo) // 2]
        for j in todo:
            m, blind = snaps[j], reviews[j]['blind_score']
            self.db.log(uid, 'open_joint', hid, 2, j, session=self.session)
            self._work(uid, hid, 2, self._seconds(16 if reviews[j]['differs'] == 1 else 6))
            decision, revised = 'keep', None
            if reviews[j]['differs'] == 1 and self.rng.random() < e.revise:
                if self.rng.random() < 0.7 or abs(m.grade - blind) == 1:
                    revised = m.grade
                else:
                    revised = blind + (1 if m.grade > blind else -1)
                decision = 'revise'
            in_range = blind is not None and m.range_lo <= blind <= m.range_hi
            range_ok = bool(self.rng.random() < (0.8 if in_range else 0.45))
            cam = int(self.rng.choice([1, 2, 3, 4, 5], p=[0.08, 0.17, 0.3, 0.3, 0.15]))
            self.db.set_phase2(hid, j, decision, revised, range_ok, cam, session=self.session)
            self._maybe_break(uid, hid, 2)
        if state == 'done':
            self.clock.t += float(self.rng.uniform(3, 15))
            note = 'Catatan simulasi.' if self.rng.random() < 0.1 else None
            self.db.finish_hand(hid, note, session=self.session)


def run(
    store: Store,
    clock: Clock,
    scenario: str,
    rows: list[HandRow],
    practice: HandRow,
    joints: tuple[str, ...],
    labels: dict[tuple[str, str], int],
    practice_labels: dict[tuple[str, str], int],
    snapshot: Callable[[str, str], ModelSnapshot],
    model_meta: dict,
    priority_digest: str,
    seed: int,
) -> list[Plan]:
    """Fill ``store`` (a new, empty database) with one scenario; returns the plans it followed."""
    if store.users():
        raise ValueError(f'{store.path} is not empty: simulated data goes only into a new database')
    clock.t = START
    ctx = store.context_id(
        'simulasi', SIMULATED_COMMIT, model_meta['run'], int(model_meta['seed']), model_meta['weights_sha256'],
        priority_digest,
    )  # fmt: skip
    admin = store.create_user('sim_admin', 'Superadmin (simulasi)', '!', 'superadmin')
    sim = Simulator(store, clock, joints, labels, snapshot, ctx, seed)
    trial = next(r for r in rows if r.tier == 'P1')  # a superadmin trial: must stay out of the export
    sim._new_session()
    sim.hand(EXPERTS[0], admin, trial, 'done', labels)
    out = plans(scenario, rows, seed)
    for i, p in enumerate(out):
        sim.expert(p.expert, practice, practice_labels, p, START + (i + 1) * 86_400 * 1.5)
    return out
