"""B-spline approximation of a set of knots.

Thin wrapper around :class:`scipy.interpolate.BSpline` (de Boor's algorithm),
adding a ``periodic`` option for periodic approximation, as in the Matlab
``BSpline.m`` and ``bspline_auto.m`` of MTEX2Gmsh.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline


def bspline(knots: np.ndarray, order: int = 3, nint: int = 10, periodic: bool = False) -> np.ndarray:
    """B-spline approximation from a set of coordinates.

    Parameters
    ----------
    knots : (n, 2) array_like
        Knot coordinates: ``knots[i, j]`` is the ``j``-th coordinate of the
        ``i``-th knot.
    order : int, optional
        Spline order (polynomial degree ``order - 1``), by default 3
        (quadratic B-splines).
    nint : int, optional
        Number of sampled points per knot interval, by default 10.
    periodic : bool, optional
        If True, periodic conditions are used at the end knots. This remains
        an approximation, not an interpolation: the knots stay control
        points. By default False.

    Returns
    -------
    (m, 2) ndarray
        The sampled B-spline curve (``(nint - 1) * (n - 1) + 1`` points for
        open splines; only the periodic part is kept for closed ones).
    """
    knots = np.asarray(knots, dtype=float)
    knots_in = knots
    if periodic:
        knots = np.vstack([knots[-order:], knots, knots[:order]])

    p, q = knots.shape
    if p <= 2:
        return knots.copy()

    n = (nint - 1) * (p - 1) + 1  # overall number of queried points
    y = np.linspace(0, 1, n)

    order = min(order, p)
    t = np.concatenate([np.zeros(order - 1), np.linspace(0, 1, p - order + 2), np.ones(order - 1)])

    BS = BSpline(t, knots, order - 1, extrapolate=False)(y)
    BS[0, :] = knots[0, :]
    BS[-1, :] = knots[-1, :]

    if periodic:
        # 1-based bounds of the periodic part, as in the Matlab code
        k = np.searchsorted(t, y[:-1], side="right") - 1
        m = np.arange(1, n)
        low = k <= order
        high = k >= p - order + 1
        m_min = int(m[low].max()) if low.any() else 1
        m_max = int(m[high].min()) if high.any() else n
        BS = BS[m_min - 1 : m_max - 1, :]
        if BS.shape[0] == 0:
            # Degenerate (too short) periodic input: fall back to the knots
            return knots_in.copy()
        BS[-1, :] = BS[0, :]
    return BS


def bspline_auto(V: np.ndarray, nint: int = 10) -> np.ndarray:
    """Automatic choice of the B-spline order for a polyline ``V``.

    Closed polylines (first knot == last knot) use a periodic B-spline,
    open ones a clamped B-spline of order 4.

    Parameters
    ----------
    V : (n, 2) array_like
        Coordinates of the polyline vertices.
    nint : int, optional
        Number of sampled points per knot interval, by default 10.

    Returns
    -------
    (m, 2) ndarray
        The sampled B-spline curve.
    """
    V = np.asarray(V, dtype=float)
    if np.array_equal(V[0], V[-1]):
        order = 3 if len(V) == 4 else 4
        return bspline(V[:-1], order=order, nint=nint, periodic=True)
    return bspline(V, order=4, nint=nint)
