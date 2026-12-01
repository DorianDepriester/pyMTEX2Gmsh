"""Run the Gmsh meshing through the official Gmsh Python SDK (``pip install gmsh``).

This replaces the shell call to the ``gmsh`` binary of the original Matlab
toolbox: the generated ``.geo`` file is parsed and executed in-process
(``gmsh.merge``), which also runs the ``Mesh 2`` / ``Mesh 3`` commands it
contains, then the mesh is written to the requested file.
"""

from __future__ import annotations

import numpy as np


class GmshRunError(RuntimeError):
    """Raised when the Gmsh SDK fails to mesh or read a geometry."""


def run_gmsh(geo_path: str, out_path: str, verbosity: int = 4) -> int:
    """Execute ``geo_path`` with Gmsh and write the mesh to ``out_path``.

    Parameters
    ----------
    geo_path : str
        Path of the ``.geo`` file to execute (``gmsh.merge``), which also
        runs the ``Mesh 2`` / ``Mesh 3`` commands it contains.
    out_path : str
        Path of the mesh file to write.
    verbosity : int, optional
        Gmsh verbosity (``General.Verbosity``), by default 4.

    Returns
    -------
    int
        0 on success.

    Raises
    ------
    GmshRunError
        If the Gmsh SDK is missing or fails to mesh.
    """
    try:
        import gmsh
    except ImportError as exc:
        raise GmshRunError(
            "The Gmsh Python SDK is required to run the meshing. It is a core dependency of "
            "mtex2gmsh; reinstall with 'pip install --force-reinstall mtex2gmsh' or 'pip install gmsh'."
        ) from exc
    initialized = False
    try:
        gmsh.initialize()
        initialized = True
        gmsh.option.setNumber("General.Verbosity", int(verbosity))
        gmsh.merge(geo_path)
        gmsh.write(out_path)
        return 0
    except Exception as exc:  # noqa: BLE001 - report any Gmsh failure uniformly
        raise GmshRunError(f"Gmsh failed to mesh {geo_path!r}: {exc}") from exc
    finally:
        if initialized:
            gmsh.finalize()


# Faces (as corner-node index tuples) of the supported 3D element types; the
# corner (primary) nodes come first in the Gmsh node ordering, so quadratic
# elements are handled through their linear corners.
_VOLUME_FACES = {
    4: ((0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)),  # 4-node tetrahedron
    17: ((0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)),  # 10-node tetrahedron
    5: ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),  # 8-node hexahedron
    12: ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),  # 27-node hexahedron
    6: ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),  # 6-node wedge
    13: ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),  # 18-node wedge
    7: ((0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),  # 5-node pyramid
    14: ((0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),  # 14-node pyramid
}


def read_surface_mesh(filepath: str, top_view: bool = True):
    """Read a Gmsh mesh file and extract its surface elements, grouped by physical group.

    For 3D meshes (whose ``.msh`` usually stores only the volume elements),
    the outer skin is rebuilt from the volume elements: a face seen only once
    is on the boundary. The Gmsh SDK is imported lazily, like in
    :func:`run_gmsh`.

    Parameters
    ----------
    filepath : str
        Path of the ``.msh`` file to read.
    top_view : bool, optional
        For 3D meshes, keep only the top faces of the outer skin (all their
        nodes at the maximum z), so that projecting on XY shows the upper
        surface and not the back (z=0) faces; pass False to get the whole
        skin. By default True.

    Returns
    -------
    coords : (n, 2) ndarray
        XY coordinates of the mesh nodes.
    groups : list of (str, list of (k, 2) ndarray, list of (k, 2) ndarray)
        One ``(label, polygons, lines)`` tuple per physical group, where
        ``polygons`` holds the surface elements (drawn from their corner
        nodes so that quadratic elements are rendered correctly) and
        ``lines`` the 1D elements.

    Raises
    ------
    GmshRunError
        If the Gmsh SDK is missing or fails to read the mesh.
    """
    try:
        import gmsh
    except ImportError as exc:
        raise GmshRunError(
            "The Gmsh Python SDK is required to read a mesh. It is a core dependency of "
            "mtex2gmsh; reinstall with 'pip install --force-reinstall mtex2gmsh' or 'pip install gmsh'."
        ) from exc
    initialized = False
    try:
        gmsh.initialize()
        initialized = True
        gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.open(str(filepath))
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords3 = np.asarray(node_coords, dtype=float).reshape(-1, 3)
        coords = coords3[:, :2]
        index_of = {int(t): i for i, t in enumerate(node_tags)}

        surf_label, vol_label, line_label = {}, {}, {}
        phys = gmsh.model.getPhysicalGroups()
        if phys:
            for dim, ptag in phys:
                label = gmsh.model.getPhysicalName(dim, ptag) or f"group {ptag}"
                target = {1: line_label, 2: surf_label, 3: vol_label}.get(dim)
                if target is not None:
                    for e in gmsh.model.getEntitiesForPhysicalGroup(dim, ptag):
                        target[int(e)] = label
        else:  # no physical groups: fall back to all entities
            for _, e in gmsh.model.getEntities(1):
                line_label[e] = f"curve {e}"
            for _, e in gmsh.model.getEntities(2):
                surf_label[e] = f"surface {e}"
            for _, e in gmsh.model.getEntities(3):
                vol_label[e] = f"volume {e}"

        groups = {}

        def bucket(label):
            return groups.setdefault(label, {"polys": [], "lines": []})

        for d, label_map, key in ((2, surf_label, "polys"), (1, line_label, "lines")):
            for _, e in gmsh.model.getEntities(d):
                etypes, _, enodes = gmsh.model.mesh.getElements(d, e)
                for et, nodes in zip(etypes, enodes):
                    _, _, _, nnodes, _, nprimary = gmsh.model.mesh.getElementProperties(int(et))
                    arr = np.asarray(nodes, dtype=np.int64).reshape(-1, nnodes)
                    b = bucket(label_map.get(e, f"entity {e}"))
                    for elem in arr:
                        b[key].append(coords[[index_of[int(t)] for t in elem[:nprimary]]])

        # Outer skin of the 3D meshes: faces of the volume elements seen only once
        face_count, face_nodes, face_owner = {}, {}, {}
        for _, e in gmsh.model.getEntities(3):
            label = vol_label.get(e, f"volume {e}")
            etypes, _, enodes = gmsh.model.mesh.getElements(3, e)
            for et, nodes in zip(etypes, enodes):
                _, _, _, nnodes, _, nprimary = gmsh.model.mesh.getElementProperties(int(et))
                arr = np.asarray(nodes, dtype=np.int64).reshape(-1, nnodes)[:, :nprimary]
                for elem in arr:
                    for f in _VOLUME_FACES.get(int(et), ()):
                        fn = [int(x) for x in elem[list(f)]]
                        key = tuple(sorted(index_of[t] for t in fn))
                        face_count[key] = face_count.get(key, 0) + 1
                        face_nodes[key] = fn
                        face_owner[key] = label
        zmax = float(coords3[:, 2].max())
        ztol = 1e-9 * max(float(np.ptp(coords3[:, 2])), 1.0)
        for key, count in face_count.items():
            if count == 1:
                fn = face_nodes[key]
                if top_view and float(coords3[[index_of[t] for t in fn], 2].min()) < zmax - ztol:
                    continue  # back (bottom) or lateral face: hidden in a top view
                bucket(face_owner[key])["polys"].append(coords[[index_of[t] for t in fn]])

        return coords, [(label, g["polys"], g["lines"]) for label, g in groups.items()]
    except GmshRunError:
        raise
    except Exception as exc:  # noqa: BLE001 - report any Gmsh failure uniformly
        raise GmshRunError(f"Gmsh failed to read {filepath!r}: {exc}") from exc
    finally:
        if initialized:
            gmsh.finalize()
