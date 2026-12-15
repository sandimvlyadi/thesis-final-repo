"""Prediction page: an uploaded hand radiograph -> the dataset hand it is, its joint boxes, and the model's grade,
probabilities and conformal range for every joint.

There is no joint detector. The uploaded image must be one of the dataset's hand radiographs, pixel for pixel, and
the joint boxes come from the dataset's annotation. Each joint is cut from the uploaded image at its box (the same
crop as the dataset's ROI, located with ``locate_roi``), resized as the run was trained, and passed through the
model on the CPU. Temperature and conformal range come from the run's ``calibration.json`` (``sim.official``), so
the numbers match ``predictions.csv`` up to CPU-vs-GPU differences in the last digits of the logits.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from sim.catalog import HandEntry, PatientEntry, locate_roi
from sim.official import Calibration, official
from thesis_final.data.transforms import resize_roi, to_tensor

UPLOAD_TYPES = ('bmp', 'png', 'tif', 'tiff', 'jpg', 'jpeg')


# ------------------------------------------------------------------ the uploaded image


def decode_upload(data: bytes) -> np.ndarray | None:
    """Grayscale uint8 ``[H, W]`` from the uploaded file, or ``None`` when it is not an 8-bit image.

    A colour file whose three channels are equal (a greyscale image saved as RGB) keeps its grey values exactly;
    an alpha channel is dropped.
    """
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint8:
        return None
    if img.ndim == 2:
        return img
    if img.ndim != 3:
        return None
    if img.shape[2] == 1:
        return img[..., 0].copy()
    rgb = img[..., :3]
    if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2]):
        return rgb[..., 0].copy()
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)


def image_size(path: Path) -> tuple[int, int] | None:
    """``(height, width)`` of an image file: from the header for BMP, otherwise by reading it."""
    try:
        with path.open('rb') as f:
            head = f.read(26)
    except OSError:
        return None
    if head[:2] == b'BM' and len(head) >= 26:
        (dib,) = struct.unpack('<I', head[14:18])
        w, h = struct.unpack('<hh', head[18:22]) if dib == 12 else struct.unpack('<ii', head[18:26])
        return abs(h), w
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if img is None else img.shape[:2]


# ------------------------------------------------------------------ finding the hand in the dataset


@dataclass(frozen=True)
class HandRef:
    split: str
    patient: str
    visit_date: str
    hand: HandEntry


@dataclass
class HandIndex:
    hands: dict[str, HandRef] = field(default_factory=dict)  # case -> hand
    by_size: dict[tuple[int, int], list[str]] = field(default_factory=dict)  # (height, width) -> cases


def present_splits(
    be_root: Path, splits: tuple[str, ...], annotation_file: str = '_annotation_be_scores.json'
) -> list[str]:
    """The splits whose annotation file is on disk: the server holds only test and val of RAM-H1200."""
    return [s for s in splits if (be_root / s / annotation_file).is_file()]


def build_index(splits: dict[str, dict[str, PatientEntry]]) -> HandIndex:
    """Every hand radiograph of the given splits, by case and by image size."""
    index = HandIndex()
    for split, patients in splits.items():
        for pat in patients.values():
            for vis in pat.visits.values():
                for hand in vis.hands.values():
                    size = image_size(hand.hand_path)
                    if size is None:
                        continue
                    index.hands[hand.case] = HandRef(split, pat.patient, vis.date, hand)
                    index.by_size.setdefault(size, []).append(hand.case)
    return index


def _read_grey(path: Path) -> np.ndarray | None:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def find_hand(
    img: np.ndarray, index: HandIndex, name: str | None = None, read: Callable[[Path], np.ndarray | None] = _read_grey
) -> HandRef | None:
    """The dataset hand whose radiograph equals ``img`` pixel for pixel, or ``None``.

    The file name is only a hint for the order of the comparisons: a renamed file is still found, and a file named
    after one hand but holding another is matched by its pixels.
    """
    stem = Path(name).stem if name else None
    candidates = index.by_size.get(img.shape[:2], [])
    order = ([stem] if stem in candidates else []) + [c for c in candidates if c != stem]
    for case in order:
        ref = index.hands[case]
        known = read(ref.hand.hand_path)
        if known is not None and known.shape == img.shape and np.array_equal(known, img):
            return ref
    return None


# ------------------------------------------------------------------ best-predicted hands (examples to pick)


@dataclass(frozen=True)
class RankedHand:
    case: str
    joints: int
    exact: int  # joints whose predicted grade is the dataset grade
    pred_total: int
    true_total: int
    eroded: int  # joints with a dataset grade above 0
    confidence: float  # mean highest probability

    @property
    def total_error(self) -> int:
        return abs(self.pred_total - self.true_total)


def rank_key(h: RankedHand) -> tuple:
    """Most joints exactly right, then the smallest error of the hand score, then the most eroded joints, then the
    highest mean confidence; the case name breaks ties."""
    return (-h.exact, h.total_error, -h.eroded, -h.confidence, h.case)


def best_hands(predictions_csv: Path, n: int = 10, min_joints: int = 16) -> list[RankedHand]:
    """The ``n`` hands of a run's ``predictions.csv`` (test split) that the model graded best (``rank_key``).

    Only hands with all ``min_joints`` joints and some erosion in the dataset: a hand graded 0 everywhere is easy and
    shows little.
    """
    import pandas as pd

    d = pd.read_csv(predictions_csv)
    probs = [c for c in d.columns if c.startswith('p_')]
    d['exact'] = d['pred_grade'] == d['true_grade']
    d['conf'] = d[probs].max(axis=1)
    h = d.groupby('case').agg(
        joints=('joint', 'size'),
        exact=('exact', 'sum'),
        pred_total=('pred_grade', 'sum'),
        true_total=('true_grade', 'sum'),
        eroded=('true_grade', lambda s: int((s > 0).sum())),
        confidence=('conf', 'mean'),
    )
    h = h[(h['joints'] >= min_joints) & (h['true_total'] > 0)].reset_index()
    hands = [
        RankedHand(
            str(r.case), int(r.joints), int(r.exact), int(r.pred_total), int(r.true_total), int(r.eroded),
            float(r.confidence),
        )
        for r in h.itertuples()
    ]  # fmt: skip
    return sorted(hands, key=rank_key)[:n]


def ranked(p: HandPrediction) -> RankedHand:
    """The ranking numbers of a prediction made on the page (CPU), to rank the examples as the page will show them."""
    return RankedHand(
        p.ref.hand.case,
        len(p.joints),
        sum(j.grade == j.label for j in p.joints),
        p.total,
        p.total_label,
        sum(j.label > 0 for j in p.joints),
        sum(j.confidence for j in p.joints) / max(1, len(p.joints)),
    )


# ------------------------------------------------------------------ joints and the model


@dataclass
class Crop:
    joint: str
    x: int  # crop in hand-image pixels
    y: int
    w: int
    h: int
    exact: bool  # the crop equals the dataset's ROI file pixel for pixel
    roi: np.ndarray  # uint8, cut from the uploaded image
    label: int  # dataset grade


@dataclass
class JointPrediction:
    joint: str
    x: int
    y: int
    w: int
    h: int
    exact: bool
    roi: np.ndarray  # uint8, the crop at its own resolution
    model_input: np.ndarray  # uint8 [S, S], what the model sees
    logits: np.ndarray  # [K]
    probs: list[float]  # softmax(z / T), per class index
    in_set: list[bool]  # conformal set (before gap filling), per class index
    grade: int  # SvdH grade of the highest probability
    lo: int  # conformal range, SvdH grades
    hi: int
    label: int  # dataset grade

    @property
    def confidence(self) -> float:
        return max(self.probs)


@dataclass
class HandPrediction:
    ref: HandRef
    classes: tuple[int, ...]
    T: float
    alpha: float
    joints: list[JointPrediction]

    @property
    def total(self) -> int:
        return sum(j.grade for j in self.joints)

    @property
    def total_lo(self) -> int:
        return sum(j.lo for j in self.joints)

    @property
    def total_hi(self) -> int:
        return sum(j.hi for j in self.joints)

    @property
    def total_label(self) -> int:
        return sum(j.label for j in self.joints)


def crop_joints(
    img: np.ndarray, hand: HandEntry, joints: tuple[str, ...], read: Callable[[Path], np.ndarray | None] = _read_grey
) -> list[Crop]:
    """The annotated joints of ``hand`` (in ``joints`` order), each cut from ``img`` where the dataset cut its ROI.

    The ROI file gives the crop size and confirms the origin (``locate_roi``); without it the rounded box is used.
    """
    out = []
    for name in joints:
        entry = hand.joints.get(name)
        if entry is None:
            continue
        roi_file = read(entry.roi_path)
        if roi_file is not None:
            loc = locate_roi(img, roi_file, entry.bbox)
            x, y, w, h, exact = loc.x, loc.y, loc.w, loc.h, loc.exact
        else:
            bx, by, bw, bh = entry.bbox
            x, y, w, h, exact = round(bx), round(by), round(bw), round(bh), False
        roi = img[max(y, 0) : y + h, max(x, 0) : x + w]
        if roi.size == 0:
            continue
        out.append(Crop(name, x, y, w, h, exact, np.ascontiguousarray(roi), entry.label))
    return out


def predict_hand(
    img: np.ndarray,
    ref: HandRef,
    joints: tuple[str, ...],
    model,
    input_size: int,
    resize_mode: str,
    resize_impl: str,
    in_channels: int,
    normalize: str,
    cal: Calibration,
    classes: tuple[int, ...],
) -> HandPrediction:
    """Every annotated joint of the hand through the model (one CPU batch), then temperature and conformal range."""
    import torch

    crops = crop_joints(img, ref.hand, joints)
    inputs = [resize_roi(c.roi, input_size, resize_mode, resize_impl) for c in crops]
    if crops:
        with torch.no_grad():
            x = torch.stack([to_tensor(m, in_channels, normalize) for m in inputs])
            logits = model(x).float().numpy()
    else:
        logits = np.zeros((0, len(classes)), np.float32)
    out = []
    for c, m, z in zip(crops, inputs, logits, strict=True):
        o = official(z, cal)
        out.append(
            JointPrediction(
                joint=c.joint,
                x=c.x,
                y=c.y,
                w=c.w,
                h=c.h,
                exact=c.exact,
                roi=c.roi,
                model_input=m,
                logits=np.asarray(z),
                probs=[float(p) for p in o.p],
                in_set=list(o.in_set),
                grade=classes[o.top1],
                lo=classes[o.lo],
                hi=classes[o.hi],
                label=c.label,
            )
        )
    return HandPrediction(ref, tuple(classes), cal.T, cal.alpha, out)
