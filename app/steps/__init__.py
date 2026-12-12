"""One module per step of the simulation page; each has ``render(ctx)``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from settings import Settings
from sim.catalog import HandEntry, JointEntry, PatientEntry, RunInfo, VisitEntry
from sim.recipe import Recipe


@dataclass
class Ctx:
    """Everything the steps need about the current selection."""

    s: Settings
    run: RunInfo
    seed: int
    split: str
    patient: PatientEntry
    visit: VisitEntry
    hand: HandEntry
    joint: str
    entry: JointEntry
    hand_img: np.ndarray | None
    roi: np.ndarray  # uint8, as stored
    recipe: Recipe
    roi_in: np.ndarray  # uint8 after resizing (the model's image input)
    show_labels: bool = True  # False for experts: dataset labels stay hidden (protocol)
