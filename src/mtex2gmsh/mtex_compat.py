"""Small compatibility helpers around the Python port of MTEX (``mtex``).

These mirror the helper functions of the original Matlab toolbox
(``grainVertices.m``, ``grainNumPixel.m`` and ``Vtx_onBounds.m``) and hide the
small API differences of the ``mtex`` Python package.

Note: in the Python port of MTEX, ``grainBoundary.V`` holds *all* the vertices
of the underlying grid (used or not), whereas MTEX-Matlab's ``grainVertices``
only exposes the vertices actually used by the boundary segments. We therefore
compact the vertex list to ``V_used`` (and remap ``F`` and the triple-point
vertex ids accordingly), so that ``GmshGeo.V`` matches the Matlab toolbox.
"""

from __future__ import annotations

import numpy as np


def compact_vertices(grains):
    """Compact the vertex list to the vertices actually used by the boundary.

    Parameters
    ----------
    grains : mtex.grain2d
        The grains.

    Returns
    -------
    V : ndarray, shape (n_used, 2)
        Coordinates of the used vertices.
    F : ndarray, shape (n, 2)
        0-based segment endpoints, reindexed into ``V``.
    tp_vertex_id : ndarray
        0-based indices of the triple points in ``V``.
    """
    gB = grains.boundary
    V = np.asarray(gB.V, dtype=float)
    used = np.asarray(gB.V_used, dtype=np.int64)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    Vc = V[used][:, :2]
    Fc = remap[np.asarray(gB.F, dtype=np.int64)]
    tp = remap[np.asarray(grains.triplePoints.vertexId, dtype=np.int64)]
    return Vc, Fc, tp


def grain_vertices(grains) -> np.ndarray:
    """Coordinates of all *used* grain vertices.

    Parameters
    ----------
    grains : mtex.grain2d
        The grains.

    Returns
    -------
    ndarray, shape (n, 2)
        The returned array is indexed the same way as the remapped ``F``
        returned by :func:`compact_vertices` (0-based, as in ``mtex``).
    """
    return compact_vertices(grains)[0]


def set_grain_vertices(grains, V: np.ndarray):
    """Update the x, y coordinates of the (used) grain vertices.

    Parameters
    ----------
    grains : mtex.grain2d
        The grains (modified in place).
    V : ndarray, shape (n, 2)
        New coordinates of the used vertices.

    Returns
    -------
    mtex.grain2d
        The ``grains`` object.
    """
    V = np.asarray(V, dtype=float)
    gB = grains.boundary
    full = np.asarray(gB.V, dtype=float).copy()
    full[np.asarray(gB.V_used, dtype=np.int64), :2] = V
    gB.V = full
    return grains


def grain_num_pixel(grains) -> np.ndarray:
    """Number of pixels (measurements) in each grain.

    Parameters
    ----------
    grains : mtex.grain2d
        The grains.

    Returns
    -------
    ndarray
        Number of pixels per grain.
    """
    if hasattr(grains, "numPixel"):
        return np.asarray(grains.numPixel)
    return np.asarray(grains.grainSize)


def vtx_on_bounds(F, grainId) -> np.ndarray:
    """Indices of the vertices on the map border (ROI).

    Parameters
    ----------
    F : ndarray, shape (n, 2)
        0-based segment endpoints.
    grainId : ndarray, shape (n, 2)
        Grain ids on both sides of each segment (0 = outside the ROI).

    Returns
    -------
    ndarray
        0-based indices (into the compacted ``V``) of the border vertices.
    """
    outer_boundary_id = np.any(np.asarray(grainId) == 0, axis=1)
    return np.unique(np.asarray(F)[outer_boundary_id])
