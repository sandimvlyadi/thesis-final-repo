"""What can be simulated: model runs, and the dataset as patients -> visits -> hands -> joints.

Dataset layout (RAM-H1200 v1), with ``be_root`` = ``<dataset>/SvdH_Scoring/SvdH_BE_Scoring``:

- joint ROIs: ``<be_root>/<split>/<case>/<joint>.bmp`` and grades in ``<be_root>/<split>/_annotation_be_scores.json``;
- joint boxes: ``<be_root>/<split>/_annotations_be_joint_detection.coco.json``;
- full hand radiographs: ``<dataset>/Segmentation/<split>/<case>.bmp``;
- per-image metadata: ``<dataset>/Metadata.xlsx`` (one row per visit, keyed by the case name without the side).

Every ROI is an axis-aligned crop of its hand radiograph (the box ``angle`` is not used). For the test split the crop
origin is the rounded box origin for all 4,272 joints; ``locate_roi`` still confirms it pixel for pixel and falls
back to other origins, so a different rounding in another split or dataset version is reported, not hidden.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from thesis_final.data.records import load_records, parse_case

DETECTION_FILE = '_annotations_be_joint_detection.coco.json'


# ------------------------------------------------------------------ model runs


@dataclass(frozen=True)
class RunInfo:
    """A run folder that finished calibration (stage 5) for at least one seed."""

    name: str
    path: Path
    seeds: tuple[int, ...]
    weights_run: Path | None  # run folder holding s<seed>/model_best.pt (itself, or the run whose logits it reuses)
    grouping: str
    alpha: float

    @property
    def has_weights(self) -> bool:
        return self.weights_run is not None

    @property
    def reuses_weights(self) -> bool:
        return self.weights_run is not None and self.weights_run != self.path


def _seeds(run: Path) -> tuple[int, ...]:
    out = []
    for d in run.glob('s*'):
        if d.is_dir() and d.name[1:].isdigit() and (d / 'calibration.json').is_file():
            out.append(int(d.name[1:]))
    return tuple(sorted(out))


def _has_all_weights(run: Path, seeds: tuple[int, ...]) -> bool:
    return all((run / f's{s}' / 'model_best.pt').is_file() for s in seeds)


def _source_run(run: Path, runs_root: Path) -> Path | None:
    """The run whose logits this run recalibrated (``results.json`` -> ``source_logits.dir``), found by folder name
    under ``runs_root``: the recorded path may come from another machine."""
    results = run / 'results.json'
    if not results.is_file():
        return None
    src = json.loads(results.read_text()).get('source_logits', {}).get('dir')
    if not src:
        return None
    candidate = runs_root / Path(src).name
    return candidate if candidate.is_dir() else None


def _final_recipe(run: Path, cal: dict) -> bool:
    """True unless the run uses an appendix variant (RUNBOOK sections 11-12) that this simulator does not
    reimplement: another calibration, conformal score or output form, or another training head."""
    if (cal.get('method', 'ts'), cal.get('score', 'aps'), cal.get('output', 'range')) != ('ts', 'aps', 'range'):
        return False
    from omegaconf import OmegaConf

    head = OmegaConf.select(OmegaConf.load(run / 'config.yaml'), 'train.head', default='softmax')
    return head == 'softmax'


def discover_runs(runs_root: Path) -> list[RunInfo]:
    """Run folders under ``runs_root`` with ``config.yaml`` and at least one calibrated seed, sorted by name.

    Runs of the appendix variants are left out (:func:`_final_recipe`)."""
    out = []
    if not runs_root.is_dir():
        return out
    for run in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        seeds = _seeds(run)
        if not seeds or not (run / 'config.yaml').is_file():
            continue
        weights = None
        if _has_all_weights(run, seeds):
            weights = run
        else:
            src = _source_run(run, runs_root)
            if src is not None and _has_all_weights(src, seeds):
                weights = src
        cal = json.loads((run / f's{seeds[0]}' / 'calibration.json').read_text())
        if not _final_recipe(run, cal):
            continue
        out.append(RunInfo(run.name, run, seeds, weights, str(cal.get('grouping', '?')), float(cal.get('alpha', 0))))
    return out


# ------------------------------------------------------------------ dataset index


@dataclass
class JointEntry:
    joint: str
    roi_path: Path
    bbox: tuple[float, float, float, float]  # COCO x, y, w, h in hand-image pixels
    label: int


@dataclass
class HandEntry:
    case: str
    side: str
    hand_path: Path
    joints: dict[str, JointEntry] = field(default_factory=dict)


@dataclass
class VisitEntry:
    visit: str  # the case name without the side, e.g. JP_HMCRD_P0050_20210728_6217
    date: str
    hands: dict[str, HandEntry] = field(default_factory=dict)  # side -> hand


@dataclass
class PatientEntry:
    patient: str  # e.g. HMCRD_P0050
    centre: str
    visits: dict[str, VisitEntry] = field(default_factory=dict)


def dataset_root(be_root: Path) -> Path:
    """``<dataset>`` from ``<dataset>/SvdH_Scoring/SvdH_BE_Scoring``."""
    return be_root.parents[1]


def visit_of(case: str) -> str:
    return case.rsplit('_', 1)[0]


def load_split(be_root: Path, split: str, joints: list[str]) -> dict[str, PatientEntry]:
    """Patients of one split, each with its visits, hands and the joints that have an ROI, a grade and a box."""
    records = load_records(be_root, split, joints)
    coco = json.loads((be_root / split / DETECTION_FILE).read_text())
    cats = {c['id']: c['name'] for c in coco['categories']}
    stem_of = {img['id']: Path(img['file_name']).stem for img in coco['images']}
    boxes: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    for ann in coco['annotations']:
        x, y, w, h = ann['bbox']
        boxes[(stem_of[ann['image_id']], cats[ann['category_id']])] = (float(x), float(y), float(w), float(h))

    seg = dataset_root(be_root) / 'Segmentation' / split
    patients: dict[str, PatientEntry] = {}
    for r in records:
        box = boxes.get((r['case'], r['joint']))
        if box is None:
            continue
        info = parse_case(r['case'])
        pat = patients.setdefault(info['patient'], PatientEntry(info['patient'], info['centre']))
        vis = pat.visits.setdefault(visit_of(r['case']), VisitEntry(visit_of(r['case']), info['date']))
        hand = vis.hands.setdefault(info['side'], HandEntry(r['case'], info['side'], seg / f'{r["case"]}.bmp'))
        hand.joints[r['joint']] = JointEntry(r['joint'], Path(r['img_path']), box, int(r['score']))
    for pat in patients.values():
        pat.visits = dict(sorted(pat.visits.items(), key=lambda kv: kv[1].date))
        for vis in pat.visits.values():
            vis.hands = dict(sorted(vis.hands.items()))
    return dict(sorted(patients.items()))


# ------------------------------------------------------------------ ROI provenance


@dataclass(frozen=True)
class RoiLocation:
    x: int
    y: int
    w: int
    h: int
    exact: bool  # the ROI equals hand[y:y+h, x:x+w] pixel for pixel
    rule: str  # how the origin was found: 'round', 'floor', 'round/floor', 'floor/round', 'search' or 'none'


def locate_roi(
    hand: np.ndarray, roi: np.ndarray, bbox: tuple[float, float, float, float], search: int = 2
) -> RoiLocation:
    """Where ``roi`` sits in ``hand``: tries the rounded and floored box origin, then a small neighbourhood."""
    h, w = roi.shape[:2]
    bx, by = bbox[0], bbox[1]

    def matches(x0: int, y0: int) -> bool:
        if x0 < 0 or y0 < 0 or y0 + h > hand.shape[0] or x0 + w > hand.shape[1]:
            return False
        return bool(np.array_equal(hand[y0 : y0 + h, x0 : x0 + w], roi))

    candidates = [
        ('round', round(bx), round(by)),
        ('floor', math.floor(bx), math.floor(by)),
        ('round/floor', round(bx), math.floor(by)),
        ('floor/round', math.floor(bx), round(by)),
    ]
    for rule, x0, y0 in candidates:
        if matches(x0, y0):
            return RoiLocation(x0, y0, w, h, True, rule)
    fx, fy = math.floor(bx), math.floor(by)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            if matches(fx + dx, fy + dy):
                return RoiLocation(fx + dx, fy + dy, w, h, True, 'search')
    return RoiLocation(round(bx), round(by), w, h, False, 'none')


# ------------------------------------------------------------------ metadata


@dataclass(frozen=True)
class VisitMetadata:
    sex: str | None
    age: float | None
    is_ra: bool | None
    centre: str | None


def read_metadata(path: Path) -> dict[str, VisitMetadata]:
    """``Metadata.xlsx`` keyed by visit (``Mapped Image Stem``). Empty when the file is missing."""
    if not path.is_file():
        return {}
    import pandas as pd  # openpyxl is needed for .xlsx (installed with the ``app`` extra)

    df = pd.read_excel(path)

    def val(row, col):
        v = row.get(col)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else v

    out = {}
    for _, row in df.iterrows():
        ra = val(row, 'isRA')
        age = val(row, 'Age')
        out[str(row['Mapped Image Stem'])] = VisitMetadata(
            sex=val(row, 'Sex'),
            age=float(age) if age is not None else None,
            is_ra=bool(int(ra)) if ra is not None else None,
            centre=val(row, 'Center'),
        )
    return out
