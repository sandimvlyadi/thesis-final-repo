"""Thesis figure style: Times New Roman at the final print size, Indonesian number format, fixed colours.

Colours follow the entity, never the figure: the proposed model is always blue, the benchmark ResNet orange and
MedMamba aqua (a palette that passes the colour-vision-deficiency checks for all pairs), each with its own marker
shape so that a greyscale print still tells them apart. Seeds are shades of the model's blue with distinct line
styles. Magnitudes (confusion matrices) use a single blue ramp.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

# Figures are written to files only. Override MPLBACKEND before the import: Colab exports
# module://matplotlib_inline.backend_inline, which ``import matplotlib`` rejects without matplotlib-inline.
os.environ['MPLBACKEND'] = 'agg'
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter

CM = 1 / 2.54  # inch per cm
TEXT = '#191919'
TEXT2 = '#4d4d4d'
GRID = '#e3e3e3'
REF = '#191919'

OURS = 'Model usulan'
MODEL_STYLE = {
    OURS: {'color': '#257de0', 'marker': 'o'},
    'ResNet': {'color': '#f47230', 'marker': 's'},
    'MedMamba': {'color': '#00b894', 'marker': 'D'},
}
SEED_COLORS = ('#84b9f3', '#257de0', '#0f4a96')
SEED_LINES = ('-', '--', ':')
BLUE_RAMP = ('#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e')
CMAP = LinearSegmentedColormap.from_list('thesis_blue', BLUE_RAMP)

FONT_FALLBACK = ('Liberation Serif', 'Nimbus Roman', 'TeX Gyre Termes', 'Tinos', 'DejaVu Serif')


def resolve_font(name: str) -> str:
    """The first installed font of ``name`` and the metric-compatible fallbacks."""
    for family in (name, *FONT_FALLBACK):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        return family
    return 'serif'


class Style:
    """rcParams plus number formatting for one figure set."""

    def __init__(self, font: str = 'Times New Roman', width_cm: float = 14.0, decimal_comma: bool = True):
        self.font = resolve_font(font)
        self.width = width_cm * CM
        self.decimal_comma = decimal_comma
        plt.rcParams.update(
            {
                'font.family': 'serif',
                'font.serif': [self.font],
                'mathtext.fontset': 'stix',
                'font.size': 9,
                'axes.titlesize': 9,
                'axes.labelsize': 9,
                'xtick.labelsize': 8,
                'ytick.labelsize': 8,
                'legend.fontsize': 8,
                'axes.edgecolor': TEXT2,
                'axes.linewidth': 0.6,
                'axes.labelcolor': TEXT,
                'axes.titlecolor': TEXT,
                'xtick.color': TEXT2,
                'ytick.color': TEXT2,
                'xtick.labelcolor': TEXT,
                'ytick.labelcolor': TEXT,
                'xtick.major.width': 0.6,
                'ytick.major.width': 0.6,
                'xtick.major.size': 3,
                'ytick.major.size': 3,
                'axes.spines.top': False,
                'axes.spines.right': False,
                'axes.grid': False,
                'grid.color': GRID,
                'grid.linewidth': 0.6,
                'legend.frameon': False,
                'lines.linewidth': 1.4,
                'lines.solid_capstyle': 'round',
                'pdf.fonttype': 42,  # TrueType embedded: text stays editable and searchable
                'ps.fonttype': 42,
                'svg.fonttype': 'none',
                'figure.dpi': 100,
                'savefig.facecolor': 'white',
            }
        )

    # ---------------------------------------------------------------- numbers

    def num(self, x: float | None, nd: int = 2) -> str:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return '–'
        s = f'{x:,.{nd}f}'
        if self.decimal_comma:
            s = s.replace(',', '\0').replace('.', ',').replace('\0', '.')
        return s.replace('-', '−')

    def pct(self, x: float | None, nd: int = 1) -> str:
        """``x`` is a proportion; returns the percentage without the sign."""
        return self.num(None if x is None else 100 * x, nd)

    def figure(self, height_cm: float, ncols: int = 1, nrows: int = 1, width_cm: float | None = None, **kw):
        w = width_cm * CM if width_cm else self.width
        return plt.subplots(nrows, ncols, figsize=(w, height_cm * CM), layout='constrained', **kw)

    # ---------------------------------------------------------------- output

    def _localise_ticks(self, fig) -> None:
        if not self.decimal_comma:
            return
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                if type(axis.get_major_formatter()) is ScalarFormatter:
                    axis.set_major_formatter(_CommaFormatter())

    def save(self, fig, out_dir: Path, name: str, formats: list[str], dpi: int) -> list[Path]:
        self._localise_ticks(fig)
        meta = {
            'pdf': {'CreationDate': None, 'Creator': 'thesis_final'},
            'png': {'Software': 'thesis_final'},
            'svg': {'Date': None},
        }
        paths = []
        for ext in formats:
            path = out_dir / f'{name}.{ext}'
            fig.savefig(path, dpi=dpi, metadata=meta[ext])
            paths.append(path)
        plt.close(fig)
        return paths


class _CommaFormatter(ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace('.', ',')


def panel_title(ax, letter: str, text: str = '') -> None:
    ax.set_title(f'({letter}) {text}'.rstrip(), loc='left', fontsize=9, pad=4)


def light_grid(ax, axis: str = 'y') -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
