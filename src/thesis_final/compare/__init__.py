"""Paired comparison of run folders and against the published benchmark, with Holm correction."""

from .core import CompareError, holm, run_compare

__all__ = ['CompareError', 'holm', 'run_compare']
