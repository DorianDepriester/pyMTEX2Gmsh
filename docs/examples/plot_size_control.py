"""
======================
Controlling mesh size
======================

Three ways to locally refine the mesh:

* `gradient`: element size = ``element_size + gradient * d``, with ``d`` the
  distance to the nearest grain boundary (fine at the boundaries, coarse in
  the grain interior),
* `local_size`: a {class}`~mtex2gmsh.LocalSize` object giving a per-grain size
  and slope,
* `curvature`: size driven by the local curvature of the boundaries.

The meshes are generated and their node/element counts compared.
"""

import os

import gmsh
import mtex

from mtex2gmsh import GmshGeo, LocalSize

OUT = "output"
os.makedirs(OUT, exist_ok=True)

ebsd = mtex.mtexdata("small")
grains = mtex.calcGrains(ebsd[ebsd.isIndexed])
G = GmshGeo(grains)
print(G)


def mesh_stats(path):
    """Return (number of nodes, number of elements) of a .msh file."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.open(path)
    n_nodes = len(gmsh.model.mesh.getNodes()[0])
    _, _, elem_tags = gmsh.model.mesh.getElements()
    n_elems = sum(len(t) for t in elem_tags)
    gmsh.finalize()
    return n_nodes, n_elems


# Uniform element size
G.mesh(os.path.join(OUT, "uniform.msh"), element_type="Tri", element_size=100, verbosity=0)

# Size gradient from the grain boundaries
G.mesh(os.path.join(OUT, "gradient.msh"), element_type="Tri", element_size=150, gradient=0.5, verbosity=0)

# Per-grain local size: size 30 at the boundary of grains 5 and 7, slope 0.5
ls = LocalSize([5, 7], 30, 0.5)
G.mesh(os.path.join(OUT, "local_size.msh"), element_type="Tri", element_size=100, local_size=ls, verbosity=0)

# Curvature-based sizing (5 nodes per 2*pi)
G.mesh(os.path.join(OUT, "curvature.msh"), element_type="Tri", element_size=150, curvature=5, verbosity=0)

print(f"\n{'mesh':<14} {'nodes':>8} {'elements':>10}")
for name in ["uniform", "gradient", "local_size", "curvature"]:
    n_nodes, n_elems = mesh_stats(os.path.join(OUT, name + ".msh"))
    print(f"{name:<14} {n_nodes:>8} {n_elems:>10}")
