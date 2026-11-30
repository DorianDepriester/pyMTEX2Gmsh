"""
=================================
3D meshes, periodicity, medium
=================================

Beyond 2D meshes: extruded 3D meshes (wedges by default), periodic boundary
conditions, and embedding the ROI in a surrounding medium (tetrahedra there).
Also shown: dumping the raw `.geo` file and exporting grain properties.
"""

import os

import mtex

from mtex2gmsh import GmshGeo

OUT = "output"
os.makedirs(OUT, exist_ok=True)

ebsd = mtex.mtexdata("small")
grains = mtex.calcGrains(ebsd[ebsd.isIndexed])
G = GmshGeo(grains)
print(G)

# Default: 3D mesh of linear wedge elements, element size = EBSD resolution
G.mesh(os.path.join(OUT, "wedge.msh"), verbosity=0)

# Periodic mesh along X
G.mesh(os.path.join(OUT, "periodic_x.msh"), element_type="Tri", element_size=200, periodic="x", verbosity=0)

# Embed the ROI in a surrounding medium (tetrahedra there)
roi = G.size().roi
G.mesh(
    os.path.join(OUT, "medium.msh"),
    element_type="Tet",
    element_size=200,
    medium=(roi[0] * 1.4, roi[1] * 1.4, 200),
    medium_element_size=400,
    verbosity=0,
)

# Dump the Gmsh geometry only (no meshing)
G.savegeo(os.path.join(OUT, "geometry.geo"))

# Export grain properties (ids, phases, orientations) for the FEM code
G.export_grain_props(os.path.join(OUT, "grains.csv"))

print("\nGenerated files:")
for f in sorted(os.listdir(OUT)):
    print(f"  {f:<18} {os.path.getsize(os.path.join(OUT, f)):>9} bytes")
