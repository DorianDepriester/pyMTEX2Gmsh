"""The :class:`GmshGeo` class: a Gmsh-readable description of grains.

Port of the Matlab ``@gmshGeo`` class. Construct it from an ``mtex.grain2d``
object (e.g. ``grains = mtex.calcGrains(ebsd)``).

Examples
--------
>>> import mtex
>>> from mtex2gmsh import GmshGeo
>>> ebsd = mtex.mtexdata('small')
>>> grains = mtex.calcGrains(ebsd[ebsd.isIndexed])
>>> G = GmshGeo(grains)
>>> G.mesh('small.msh')
>>> G.savegeo('geometry.geo')
>>> G.export_grain_props('grains.csv')
"""

from __future__ import annotations

import copy
import os
import tempfile
import time
import warnings
from typing import NamedTuple

import numpy as np

from .bspline import bspline_auto
from .geo_writer import MeshOptions, write_geo
from .gmsh_runner import run_gmsh
from .local_size import LocalSize
from .measure import segment_lengths
from .mtex_compat import grain_vertices
from .model import Grain
from .regularize import regularize as _regularize
from .roi import add_symmetry as _add_symmetry
from .roi import fix_rectangular_roi as _fix_rectangular_roi
from .segments import compute_segments
from .singular_points import SingularPoints


class GeoSize(NamedTuple):
    """Result of :meth:`GmshGeo.size`: number of grains and ROI dimensions.

    Attributes
    ----------
    number_of_grains : int
        Number of grains in the geometry.
    roi : (2,) ndarray
        Size of the ROI as ``[dx, dy]``.
    """

    number_of_grains: int
    roi: np.ndarray


def _check_grains(grains) -> None:
    from mtex import grain2d

    if not isinstance(grains, grain2d):
        raise TypeError("Input argument must be an mtex.grain2d object (e.g. from mtex.calcGrains(ebsd)).")


class GmshGeo:
    """Gmsh-readable description of a grain2d object.

    Single indexing selects grains: ``G[5]`` keeps only the 6th grain (Python
    0-based indexing), ``G[[0, 2, 5]]`` a list of grains, and ``G['Forsterite']``
    all the grains of the named phase.

    Parameters
    ----------
    grains : mtex.grain2d
        The grains, e.g. ``grains = mtex.calcGrains(ebsd)``.
    rectangular_roi : bool, optional
        If True (default), make the border of the ROI perfectly rectangular.

    Attributes
    ----------
    V : (n, 2) ndarray
        Vertex coordinates (BSpline knots).
    segments : list of (k,) ndarray
        Vertex-index sequences (1-based) defining the BSplines.
    grains : list of Grain
        The grains (id, phase, loops, Euler angles).
    singular_points : SingularPoints
        Triple points, corners, ...
    interfaces : dict of str to (m,) ndarray
        Mapping of an interface name (``'ROI Border'`` or
        ``'Phase1 - Phase2'``) to the array of its segment ids.
    resolution : float
        Approximate spatial resolution (mean vertex-to-vertex distance).
    """

    def __init__(self, grains, rectangular_roi: bool = True):
        _check_grains(grains)
        import mtex

        segment_seqs, outer_loops, inner_loops, sp, phase_of_segment = compute_segments(grains)
        self.V = grain_vertices(grains)
        self.segments = segment_seqs
        mineral_list = list(grains.mineralList)
        phase_ids = np.asarray(grains.phaseId, dtype=np.int64)
        phi1, Phi, phi2 = mtex.Euler(grains.meanRotation, "Bunge")
        self.grains: list[Grain] = [
            Grain(
                id=int(grains.id[i]),
                phase=mineral_list[int(phase_ids[i])],
                outer_loop=np.asarray(outer_loops[i], dtype=np.int64),
                inner_loops=[np.asarray(l, dtype=np.int64) for l in inner_loops[i]],
                phi1=float(np.asarray(phi1).ravel()[i]),
                Phi=float(np.asarray(Phi).ravel()[i]),
                phi2=float(np.asarray(phi2).ravel()[i]),
            )
            for i in range(len(grains))
        ]
        interfaces: dict[str, list[int]] = {}
        for seg_id, pid in enumerate(phase_of_segment, start=1):
            i, j = int(min(pid)), int(max(pid))
            if i <= 0:
                name = "ROI Border"
            else:
                name = f"{mineral_list[i]} - {mineral_list[j]}"
            interfaces.setdefault(name, []).append(seg_id)
        self.interfaces: dict[str, np.ndarray] = {
            name: np.asarray(ids, dtype=np.int64) for name, ids in interfaces.items()
        }
        self.singular_points: SingularPoints = sp
        self.resolution = float(
            np.mean(np.asarray(grains.perimeter, dtype=float) / np.array([len(p) for p in grains.poly]))
        )
        if rectangular_roi:
            self.fix_rectangular_roi()

    # ------------------------------------------------------------------ basics

    def __len__(self) -> int:
        return len(self.grains)

    def __getitem__(self, key) -> "GmshGeo":
        if isinstance(key, str):
            rows = [i for i, g in enumerate(self.grains) if g.phase == key]
        elif isinstance(key, (int, np.integer)):
            rows = [int(key)]
        elif isinstance(key, slice):
            rows = list(range(len(self.grains)))[key]
        else:
            rows = [int(k) for k in np.atleast_1d(key)]
        for r in rows:
            if r < 0 or r >= len(self.grains):
                raise IndexError(f"Index {r} out of range for {len(self.grains)} grains.")
        return self._subset(rows)

    def _subset(self, rows: list[int]) -> "GmshGeo":
        out = copy.deepcopy(self)
        out.grains = [self.grains[r] for r in rows]
        if not out.grains:
            out.interfaces = {}
            return out
        seg_ids = np.unique(
            np.concatenate(
                [np.abs(np.asarray(g.outer_loop)) for g in out.grains]
                + [np.abs(np.asarray(l)) for g in out.grains for l in g.inner_loops]
            )
        )
        remap = np.zeros(len(self.segments) + 1, dtype=np.int64)
        remap[seg_ids] = np.arange(1, len(seg_ids) + 1)
        out.segments = [np.asarray(self.segments[s - 1], dtype=np.int64) for s in seg_ids]
        for g in out.grains:
            g.outer_loop = np.sign(g.outer_loop) * remap[np.abs(g.outer_loop)]
            g.inner_loops = [np.sign(l) * remap[np.abs(l)] for l in g.inner_loops]
        new_interfaces = {}
        for name, ids in self.interfaces.items():
            new_ids = remap[np.asarray(ids, dtype=np.int64)]
            new_ids = new_ids[new_ids > 0]
            if len(new_ids):
                new_interfaces[name] = new_ids
        out.interfaces = new_interfaces
        return out

    def copy(self) -> "GmshGeo":
        return copy.deepcopy(self)

    def size(self) -> GeoSize:
        """Number of grains and size of the ROI.

        Returns
        -------
        GeoSize
            Number of grains and size of the ROI as ``[dx, dy]``.
        """
        vtx = self.V
        roi = np.array([vtx[:, 0].max() - vtx[:, 0].min(), vtx[:, 1].max() - vtx[:, 1].min()])
        return GeoSize(number_of_grains=len(self.grains), roi=roi)

    def segment_lengths(self) -> np.ndarray:
        """Curvilinear length of each segment (B-spline approximation).

        Returns
        -------
        (n_segments,) ndarray
            Curvilinear length of each segment.
        """
        return segment_lengths(self)

    # ------------------------------------------------------------------ geometry edits

    def fix_rectangular_roi(self) -> "GmshGeo":
        """Make the border of the ROI perfectly rectangular (in place).

        Returns
        -------
        GmshGeo
            ``self``, to allow chaining.
        """
        _fix_rectangular_roi(self)
        return self

    def add_symmetry(self, direction: str):
        """Add symmetry conditions for periodic meshing.

        Parameters
        ----------
        direction : str
            Symmetry direction: ``'x'``, ``'y'`` or ``'both'``.

        Returns
        -------
        G_sym : GmshGeo
            A new :class:`GmshGeo` with dummy singular points inserted on
            opposite sides of the ROI.
        A_seg : (n, 2) ndarray
            The pairs of symmetric segment ids.
        """
        return _add_symmetry(self, direction)

    def regularize(self, epsilon: float | None = None) -> "GmshGeo":
        """Collapse segments shorter than ``epsilon``.

        Parameters
        ----------
        epsilon : float, optional
            Segments shorter than ``epsilon`` are collapsed into vertices;
            by default the spatial resolution of the geometry.

        Returns
        -------
        GmshGeo
            ``self`` (modified in place), to allow chaining.
        """
        return _regularize(self, epsilon)

    # ------------------------------------------------------------------ export

    def savegeo(self, output_file_path: str, **kwargs) -> int:
        """Dump the geometry into an ASCII ``.geo`` file (Gmsh syntax).

        Parameters
        ----------
        output_file_path : str
            Path of the file to write; the extension is forced to ``.geo``.
        **kwargs
            The same options as :meth:`mesh` (e.g. ``element_type='Tri'``).

        Returns
        -------
        int
            0 on success.
        """
        root, ext = os.path.splitext(str(output_file_path))
        filepath = str(output_file_path) if ext.lower() == ".geo" else root + ".geo"
        return self.mesh(filepath, **kwargs)

    def mesh(
        self,
        filepath: str,
        *,
        element_size: float = 0.0,
        thickness: float = 0.0,
        gradient: float = 0.0,
        element_type: str = "Wedge",
        element_order: int = 1,
        curvature: int = 0,
        medium: tuple = (0.0, 0.0, 0.0),
        medium_element_size: float = 0.0,
        grain_prefix: str = "Grain_",
        verbosity: int = 4,
        partition: int = 0,
        periodic: str = "none",
        local_size: LocalSize | None = None,
        layers: int = 1,
        grain_boundaries_only: bool = False,
        externalize_gbs: str = "",
    ) -> int:
        """Mesh the geometry with Gmsh and export the mesh to ``filepath``.

        If ``filepath`` ends with ``.geo``, only the geometry file is written
        (no meshing). Otherwise a temporary ``.geo`` is generated and executed
        with the Gmsh Python SDK, and the mesh is saved at ``filepath`` (the
        format is inferred from the extension, e.g. ``.msh``, ``.inp``).

        Parameters
        ----------
        filepath : str
            Path of the mesh file to write (or of the ``.geo`` file to dump).
        element_size : float, optional
            Element size, by default 0 (the EBSD resolution of the geometry).
        thickness : float, optional
            Extrusion thickness for 3D meshes, by default 0 (the element
            size). Incompatible with 2D element types.
        gradient : float, optional
            Size gradient slope ``k``: the element size grows as ``s + k*d``
            at distance ``d`` from the grain boundaries, by default 0
            (constant size). Inconsistent with ``curvature`` (a warning is
            emitted if both are set).
        element_type : str, optional
            'Wedge' (default), 'Hex', 'Tet', 'Tri', 'Quad', 'HexOnly' or
            'QuadOnly'. Aliases 'Tetrahedron', 'Hexahedron', 'Brick',
            'Triangular', 'Quadrangular', ... are accepted.
        element_order : int, optional
            1 (default) or 2 for quadratic elements.
        curvature : int, optional
            Number of nodes per 2*pi for curvature-based sizing, by default 0
            (disabled).
        medium : tuple of float, optional
            ``(dx, dy[, dz])`` dimensions of a surrounding medium embedding
            the ROI, by default ``(0, 0, 0)`` (no medium).
        medium_element_size : float, optional
            Element size at the corners of the medium, by default 0 (computed
            from the distance to the ROI). Requires ``medium`` to be set.
        grain_prefix : str, optional
            Prefix of the physical group names, ``'Grain_'`` by default; an
            empty string gives plain numbering.
        verbosity : int, optional
            Gmsh verbosity, 0-10, by default 4.
        partition : int, optional
            Number of partitions for parallel computing, by default 0
            (disabled).
        periodic : str, optional
            Periodicity direction: 'x', 'y', 'both' or 'none' (default).
        local_size : LocalSize, optional
            Per-grain element sizes and gradients, by default None.
        layers : int, optional
            Number of element layers through the thickness, by default 1.
        grain_boundaries_only : bool, optional
            If True, mesh only the grain boundaries (surfacic mesh), by
            default False.
        externalize_gbs : str, optional
            If set, additionally write a surfacic grain-boundary-only mesh to
            this path, by default ``''`` (disabled).

        Returns
        -------
        int
            0 on success.

        Raises
        ------
        ValueError
            If an option value is invalid (unknown ``element_type`` or
            ``periodic`` direction, ``medium_element_size`` without
            ``medium``, ``thickness`` with a 2D element type, medium smaller
            than the ROI, unknown grain id in ``local_size``, ...).
        TypeError
            If an unknown option is passed.

        Examples
        --------
        >>> G.mesh('mesh.msh')                                        # 3D wedge, default size
        >>> G.mesh('mesh_tri.msh', element_type='Tri', element_size=8.0)
        >>> G.mesh('mesh_grad.msh', element_type='Tri', element_size=4.0, gradient=0.5)
        >>> G.mesh('mesh_periodic_x.msh', element_type='Tri', periodic='x')
        """
        options = dict(
            element_size=element_size,
            thickness=thickness,
            gradient=gradient,
            element_type=element_type,
            element_order=element_order,
            curvature=curvature,
            medium=medium,
            medium_element_size=medium_element_size,
            grain_prefix=grain_prefix,
            verbosity=verbosity,
            partition=partition,
            periodic=periodic,
            local_size=local_size,
            layers=layers,
            grain_boundaries_only=grain_boundaries_only,
            externalize_gbs=externalize_gbs,
        )
        o = MeshOptions(**options)
        if o.externalize_gbs:
            rest = {k: v for k, v in options.items() if k != "externalize_gbs"}
            rest["grain_boundaries_only"] = True
            self.mesh(o.externalize_gbs, **rest)

        filepath = str(filepath)
        export_geo = os.path.splitext(filepath)[1].lower() == ".geo"
        periodic = str(o.periodic).lower()
        if periodic in ("x", "y", "both"):
            G, a_seg = self.add_symmetry(periodic)
        elif periodic == "none":
            G, a_seg = self, None
        else:
            raise ValueError("Wrong argument for the periodic option. It can be 'x', 'y', 'both' or 'none'.")

        if export_geo:
            path_to_geo = filepath
        else:
            fd, path_to_geo = tempfile.mkstemp(suffix=".geo", prefix="mtex2gmsh_")
            os.close(fd)
        try:
            write_geo(G, path_to_geo, o, a_seg=a_seg)
            if export_geo:
                return 0
            status = run_gmsh(path_to_geo, filepath, verbosity=o.verbosity)
        finally:
            if not export_geo and os.path.exists(path_to_geo):
                max_attempts = 100
                for attempt in range(max_attempts):
                    try:
                        os.remove(path_to_geo)
                        break
                    except PermissionError:
                        if attempt == max_attempts-1:
                            warnings.warn(f"Could not remove temporary file {path_to_geo!r}")
                        time.sleep(0.1)
        return status

    def export_grain_props(self, filename: str, *props) -> None:
        """Export grain properties as tab-separated ASCII (CSV-like) data.

        Parameters
        ----------
        filename : str
            Path of the output file.
        *props : str
            Properties to export: any combination of 'GrainID', 'Phase',
            'PhaseID', 'Euler', 'Rodrigues', or 'PRISMS' alone (alias for
            'GrainID', 'Rodrigues' and 'PhaseID', suitable for
            PRISMS-Plasticity). By default 'GrainID', 'Phase' and 'Euler'
            (angles in radians).

        Raises
        ------
        ValueError
            If a property name is unknown, or 'PRISMS' is combined with
            other properties.
        """
        import mtex

        if not props:
            flags = ["GrainID", "Phase", "Euler"]
        elif len(props) == 1 and str(props[0]).upper() == "PRISMS":
            flags = ["GrainID", "Rodrigues", "PhaseID"]
        else:
            flags = [str(p) for p in props]
            valid = {"GrainID", "Phase", "PhaseID", "Euler", "Rodrigues"}
            if "PRISMS" in [f.upper() for f in flags]:
                raise ValueError("'PRISMS' cannot be used together with other arguments.")
            if not set(flags) <= valid:
                raise ValueError(
                    "Wrong property name. It can be any combination of: "
                    + ", ".join(sorted(valid))
                    + ", or 'PRISMS' alone."
                )

        columns: list[tuple[str, np.ndarray]] = []

        def add(flag: str) -> None:
            if flag == "GrainID":
                columns.append(("GrainID", np.array([g.id for g in self.grains], dtype=np.int64)))
            elif flag == "Phase":
                columns.append(("Phase", np.array([g.phase for g in self.grains], dtype=object)))
            elif flag == "Euler":
                add("phi1")
                add("Phi")
                add("phi2")
            elif flag in ("phi1", "Phi", "phi2"):
                columns.append((flag, np.array([getattr(g, flag) for g in self.grains], dtype=float)))
            elif flag == "Rodrigues":
                rot = mtex.rotation.byEuler(
                    np.array([g.phi1 for g in self.grains]),
                    np.array([g.Phi for g in self.grains]),
                    np.array([g.phi2 for g in self.grains]),
                    convention="Bunge",
                )
                rodr = mtex.Rodrigues(rot)
                columns.append(("r_x", np.asarray(rodr.x, dtype=float)))
                columns.append(("r_y", np.asarray(rodr.y, dtype=float)))
                columns.append(("r_z", np.asarray(rodr.z, dtype=float)))
            elif flag == "PhaseID":
                phases = np.array([g.phase for g in self.grains], dtype=object)
                phase_list = np.unique(phases)
                phase_id = np.array([int(np.flatnonzero(phase_list == p)[0]) + 1 for p in phases])
                columns.append(("PhaseID", phase_id.astype(np.int64)))
                print(f"In {filename}, the phases are numbered as follows:")
                for i, p in enumerate(phase_list, start=1):
                    print(f"  {i}: {p}")

        for f in flags:
            add(f)

        with open(filename, "w") as fh:
            fh.write("\t".join(name for name, _ in columns) + "\n")
            n = len(self.grains)
            for i in range(n):
                row = []
                for _, col in columns:
                    v = col[i]
                    row.append(str(v) if isinstance(v, str) else (f"{v:g}" if isinstance(v, (int, np.integer)) else f"{float(v):.17g}"))
                fh.write("\t".join(row) + "\n")

    # ------------------------------------------------------------------ plotting

    def plot(self, ax=None, nint: int = 10, **kwargs):
        """Plot the geometry with matplotlib.

        Each segment is drawn as its B-spline curve (the same ``BSpline``
        entities written to the ``.geo`` file), sampled with ``nint`` points
        per knot interval; 2-point segments are straight lines.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; a new figure is created by default.
        nint : int, optional
            Number of points sampled per knot interval, by default 10.
        **kwargs
            Extra keyword arguments forwarded to
            :meth:`matplotlib.axes.Axes.plot`.

        Returns
        -------
        matplotlib.axes.Axes
            The axes with the geometry.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        for seg in self.segments:
            pts = self.V[np.asarray(seg, dtype=np.int64) - 1]
            curve = bspline_auto(pts, nint=nint)
            ax.plot(curve[:, 0], curve[:, 1], color="k", linewidth=0.8, **kwargs)
        ax.set_aspect("equal")
        return ax

    def plot_singular_points(self, ax=None):
        """Plot the singular points over the geometry.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; the geometry itself is plotted by default.

        Returns
        -------
        matplotlib.axes.Axes
            The axes with the singular points.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            ax = self.plot()
        sp = self.singular_points
        styles = {
            "triple_points": ("o", "tab:red", "triple points"),
            "quadruple_points": ("s", "tab:green", "quadruple points"),
            "corners": ("*", "tab:blue", "ROI corners"),
            "double_points_on_border": ("^", "tab:orange", "double points on border"),
            "symmetric": ("x", "tab:purple", "symmetric points"),
        }
        for attr, (marker, color, label) in styles.items():
            ids = np.asarray(getattr(sp, attr), dtype=np.int64)
            if len(ids):
                pts = self.V[ids - 1]
                ax.scatter(pts[:, 0], pts[:, 1], marker=marker, c=color, label=label, zorder=5)
        return ax

    def __repr__(self) -> str:
        s = self.size()
        return (
            f"GmshGeo with {s.number_of_grains} grains, "
            f"{len(self.segments)} segments, {len(self.V)} vertices, "
            f"ROI {s.roi[0]:g} x {s.roi[1]:g}, resolution {self.resolution:g}"
        )
