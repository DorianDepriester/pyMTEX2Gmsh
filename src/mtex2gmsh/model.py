"""Data structures describing a meshable grain geometry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Grain:
    """Gmsh-readable description of one grain.

    Attributes
    ----------
    id : int
        Grain id.
    phase : str
        Phase (mineral) name of the grain.
    outer_loop : (k,) ndarray
        Signed segment indices of the outer loop (a negative id means the
        segment is traversed against its stored knot sequence).
    inner_loops : list of (k,) ndarray
        Signed segment indices of the inner loops (holes), by default empty.
    phi1, Phi, phi2 : float
        Bunge Euler angles (radians) of the mean orientation of the grain,
        by default 0.
    """

    id: int
    phase: str
    outer_loop: np.ndarray
    inner_loops: list = field(default_factory=list)
    phi1: float = 0.0
    Phi: float = 0.0
    phi2: float = 0.0
