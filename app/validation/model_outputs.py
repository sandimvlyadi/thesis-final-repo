"""The model outputs experts see in phase 2, computed once per run and seed and saved as a read-only file.

- Grade, probabilities and conformal range: from the run's stored test logits and ``calibration.json``, with the
  same functions as the simulation's official values (``sim.official``), so they equal ``predictions.csv``.
- CAM: ``sum_c w[k, c] * f[c] + b[k]`` on the 7x7 layer4 output, from a CPU forward pass. CAM is only a picture;
  the small CPU-vs-GPU differences in the features do not change any number above.
- Dataset labels are not written to the file, so they cannot reach an expert's page.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim.official import load_calibration, load_logits, official
from validation.store import ModelSnapshot

FORMAT = 1


@dataclass
class ModelOutputs:
    case: np.ndarray  # [N] str
    joint: np.ndarray  # [N] str
    classes: tuple[int, ...]
    grade: np.ndarray  # [N] model grade (top-1 of softmax(z / T))
    probs: np.ndarray  # [N, K] softmax(z / T)
    in_set: np.ndarray  # [N, K] conformal set before gap filling
    lo: np.ndarray  # [N] range, in grades
    hi: np.ndarray
    cam: np.ndarray  # [N, K, 7, 7] float32
    meta: dict

    def __post_init__(self) -> None:
        self._index = {(str(c), str(j)): i for i, (c, j) in enumerate(zip(self.case, self.joint, strict=True))}

    def index(self, case: str, joint: str) -> int:
        try:
            return self._index[(case, joint)]
        except KeyError:
            raise KeyError(f'no model output for {case} {joint}') from None

    def snapshot(self, case: str, joint: str) -> ModelSnapshot:
        i = self.index(case, joint)
        return ModelSnapshot(
            grade=int(self.grade[i]),
            probs={g: float(p) for g, p in zip(self.classes, self.probs[i], strict=True)},
            range_lo=int(self.lo[i]),
            range_hi=int(self.hi[i]),
            model_set=tuple(g for g, s in zip(self.classes, self.in_set[i], strict=True) if s),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            case=self.case,
            joint=self.joint,
            classes=np.asarray(self.classes),
            grade=self.grade,
            probs=self.probs,
            in_set=self.in_set,
            lo=self.lo,
            hi=self.hi,
            cam=self.cam,
            meta=np.asarray(json.dumps(self.meta, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: Path) -> ModelOutputs:
        with np.load(path, allow_pickle=False) as z:
            if 'labels' in z.files or 'gt' in z.files:
                raise ValueError(f'{path} holds dataset labels; rebuild it')
            return cls(
                case=z['case'],
                joint=z['joint'],
                classes=tuple(int(c) for c in z['classes']),
                grade=z['grade'],
                probs=z['probs'],
                in_set=z['in_set'],
                lo=z['lo'],
                hi=z['hi'],
                cam=z['cam'],
                meta=json.loads(str(z['meta'])),
            )


def official_outputs(run: Path, weights_run: Path, seed: int, split: str, classes: list[int]) -> dict[str, np.ndarray]:
    """Grade, probabilities, set and range of every stored joint (no labels)."""
    cal = load_calibration(run, seed, classes)
    stored = load_logits(weights_run, seed, split)
    rows = [official(z, cal) for z in stored['logits']]
    return {
        'case': stored['case'].astype(str),
        'joint': stored['joint'].astype(str),
        'grade': np.array([classes[o.top1] for o in rows], dtype=np.int64),
        'probs': np.array([o.p for o in rows], dtype=np.float64),
        'in_set': np.array([o.in_set for o in rows], dtype=bool),
        'lo': np.array([classes[o.lo] for o in rows], dtype=np.int64),
        'hi': np.array([classes[o.hi] for o in rows], dtype=np.int64),
        'T': np.asarray(cal.T),
    }


def compute_cams(
    model, images: np.ndarray, in_channels: int, normalize: str, batch: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """CAM [N, K, 7, 7] and CPU logits [N, K] for uint8 resized ROIs ``images`` [N, H, W]."""
    import torch

    from thesis_final.data.transforms import to_tensor

    w = model.fc.weight.detach().double()
    b = model.fc.bias.detach().double()
    cams, logits = [], []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            x = torch.stack([to_tensor(img, in_channels, normalize) for img in images[s : s + batch]])
            f = model.forward_features(x).double()  # [B, C, 7, 7]
            cams.append((torch.einsum('kc,bchw->bkhw', w, f) + b[None, :, None, None]).float().numpy())
            logits.append(model.forward_head(f.float()).numpy())
    return np.concatenate(cams), np.concatenate(logits)
