"""Shared page helpers: cached loaders, number formatting, the selected position."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import text_id as T
from settings import load_settings
from sim.catalog import PatientEntry, RunInfo, discover_runs, load_split
from sim.recipe import Recipe, load_recipe
from thesis_final.data.transforms import read_roi

# ------------------------------------------------------------------ cached loaders


@st.cache_resource
def settings():
    return load_settings()


@st.cache_data(show_spinner=False)
def runs(runs_root: str) -> list[RunInfo]:
    return discover_runs(Path(runs_root))


@st.cache_data(show_spinner=False)
def split_index(be_root: str, split: str, joints: tuple[str, ...]) -> dict[str, PatientEntry]:
    return load_split(Path(be_root), split, list(joints))


@st.cache_data(show_spinner=False, max_entries=64)
def grey(path: str) -> np.ndarray | None:
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


@st.cache_resource(show_spinner=False, max_entries=2)
def model(weights_run: str, seed: int, num_classes: int):
    """The run's ``model_best.pt`` on the CPU, in eval mode (shared by the simulation and the prediction page)."""
    from sim.forward import checkpoint_path, load_model

    run = Path(weights_run)
    return load_model(checkpoint_path(run, seed), recipe(weights_run).cfg.backbone, num_classes)


@st.cache_resource(show_spinner=False)
def recipe(run_path: str) -> Recipe:
    return load_recipe(Path(run_path))


@st.cache_data(show_spinner=False, max_entries=64)
def model_input_image(path: str, size: int, mode: str, impl: str) -> np.ndarray:
    """The uint8 ROI after resizing, exactly as the pipeline reads it."""
    return read_roi(path, size, mode, impl)


# ------------------------------------------------------------------ formatting


def num(x: float, digits: int = 1) -> str:
    """Indonesian decimal comma; a minus sign instead of a hyphen."""
    return f'{x:.{digits}f}'.replace('.', ',').replace('-', '−')


def tex(x: float, digits: int) -> str:
    """A number for LaTeX with an Indonesian decimal comma (``{,}`` keeps KaTeX from adding a space)."""
    return f'{x:.{digits}f}'.replace('.', '{,}')


def fmt_date(d: str) -> str:
    try:
        return datetime.strptime(d, '%Y%m%d').strftime('%d-%m-%Y')
    except ValueError:
        return d


# ------------------------------------------------------------------ selected position (shared by all steps)

POS_KEY = 'pos'


def get_pos(size: int) -> tuple[int, int]:
    """(y, x) in the model input grid; the centre until the user picks a pixel."""
    y, x = st.session_state.get(POS_KEY, (size // 2, size // 2))
    return min(max(int(y), 0), size - 1), min(max(int(x), 0), size - 1)


def set_pos(y: int, x: int) -> None:
    st.session_state[POS_KEY] = (int(y), int(x))


def window(center: int, half: int, size: int) -> tuple[int, int]:
    """[start, stop) of a window of ``2*half+1`` around ``center`` shifted to stay inside ``[0, size)``."""
    return span(center, 2 * half + 1, size)


def span(center: int, n: int, size: int) -> tuple[int, int]:
    """[start, stop) of ``n`` indices around ``center`` (one more after it when ``n`` is even), inside ``[0, size)``."""
    n = min(n, size)
    start = min(max(center - (n - 1) // 2, 0), size - n)
    return start, start + n


def legend(items: list[tuple[str, str]]) -> None:
    """The "Keterangan" list under a formula: each symbol, what it is, its value and where it comes from."""
    st.markdown(f'{T.LEGEND}\n' + '\n'.join(f'- {sym} = {desc}' for sym, desc in items))


def formulas(label: str, key: str):
    """The collapsible "Rumus lengkap" section at the end of a step, closed at first. The key keeps it open across
    reruns while the label changes with the position."""
    return st.expander(label, expanded=False, key=key)
