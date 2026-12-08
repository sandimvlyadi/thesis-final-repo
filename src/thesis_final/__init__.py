"""Ordinal SvdH erosion scoring per joint on hand radiographs (RAM-H1200)."""

import os

# albumentations 2.x contacts PyPI on import to check for updates; disable it so runs work offline.
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

__version__ = '1.0.0'
