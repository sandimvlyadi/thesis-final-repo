"""Shared pieces of steps 9-12 (output): the official numbers from the stored logits and the calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st

import text_id as T
from sim.official import (
    Calibration,
    CalScores,
    Official,
    TSearch,
    cal_scores,
    find,
    load_calibration,
    load_logits,
    official,
    t_search,
)
from steps import Ctx


@st.cache_resource(show_spinner=False, max_entries=8)
def _stored(weights_run: str, seed: int, split: str) -> dict[str, np.ndarray] | None:
    try:
        return load_logits(Path(weights_run), seed, split)
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner=False, max_entries=16)
def _calibration(run: str, seed: int, classes: tuple[int, ...]) -> Calibration:
    return load_calibration(Path(run), seed, list(classes))


@st.cache_resource(show_spinner=False, max_entries=8)
def temperature_search(weights_run: str, seed: int, grid: tuple[float, ...], t: float) -> TSearch | None:
    try:
        return t_search(Path(weights_run), seed, list(grid), t)
    except (FileNotFoundError, ValueError):
        return None


@st.cache_resource(show_spinner=False, max_entries=8)
def calibration_scores(weights_run: str, seed: int, t: float, alpha: float) -> CalScores | None:
    try:
        return cal_scores(Path(weights_run), seed, t, alpha)
    except (FileNotFoundError, ValueError):
        return None


@dataclass
class Out:
    classes: list[int]
    cal: Calibration
    stored: dict[str, np.ndarray]
    me: Official  # the selected joint

    def grade(self, c: int) -> str:
        return T.GRADE.format(g=self.classes[c])

    def joint(self, case: str, joint: str) -> Official | None:
        i = find(self.stored, case, joint)
        if i is None:
            return None
        return official(self.stored['logits'][i], self.cal, int(self.stored['labels'][i]))


def outputs(ctx: Ctx) -> Out | None:
    """Official numbers of the selected joint, or ``None`` (with a message) when they are not available."""
    stored = _stored(str(ctx.run.weights_run), ctx.seed, ctx.split) if ctx.run.weights_run else None
    if stored is None:
        st.info(T.OUT_NO_LOGITS)
        return None
    out = Out(list(ctx.s.classes), _calibration(str(ctx.run.path), ctx.seed, tuple(ctx.s.classes)), stored, None)
    me = out.joint(ctx.hand.case, ctx.joint)
    if me is None:
        st.info(T.OUT_NOT_FOUND)
        return None
    out.me = me
    return out


def seed_result(ctx: Ctx, seed: int) -> Official | None:
    """The selected joint's official numbers under another seed of the same run (its own logits and calibration)."""
    if not ctx.run.weights_run:
        return None
    stored = _stored(str(ctx.run.weights_run), seed, ctx.split)
    if stored is None:
        return None
    i = find(stored, ctx.hand.case, ctx.joint)
    if i is None:
        return None
    cal = _calibration(str(ctx.run.path), seed, tuple(ctx.s.classes))
    return official(stored['logits'][i], cal, int(stored['labels'][i]))
