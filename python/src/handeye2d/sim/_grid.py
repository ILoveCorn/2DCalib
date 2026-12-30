"""Sampling grids shared by the MATLAB simulators."""

from __future__ import annotations

import numpy as np


def linspace(start: float, stop: float, count: int) -> np.ndarray:
    """Use MATLAB's right endpoint when the grid contains just one sample."""
    if count == 1:
        return np.array([stop], dtype=float)
    return np.linspace(start, stop, count)
