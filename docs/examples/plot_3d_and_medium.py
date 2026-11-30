"""
=================================
3D meshes, periodicity, medium
=================================

Beyond 2D meshes: extruded 3D meshes (wedges by default), periodic boundary
conditions, and embedding the ROI in a surrounding medium (tetrahedra there).
Also shown: dumping the raw `.geo` file and exporting grain properties.
"""

import os

import matplotlib.pyplot as plt
import mtex

from mtex2gmsh import GmshGeo, plot_mesh

OUT = "output"
os.makedirs(OUT, exist_ok=True)

cs = mtex.loadCIF("Al-Aluminum.cif")  # shipped with mtex, no download
ebsd = mtex.EBSDsquare(mtex.rotation.rand(12, 12), CSList=cs, dxy=(2.0, 2.0))
grains = mtex.calcGrains(ebsd)
G = GmshGeo(grains)
print(G)

# Default: 3D mesh of linear wedge elements, element size = EBSD resolution
G.mesh(os.path.join(OUT, "wedge.msh"), verbosity=0)

# Periodic mesh along X
G.mesh(os.path.join(OUT, "periodic_x.msh"), element_type="Tri", element_size=8.0, periodic="x", verbosity=0)

# Embed the ROI in a surrounding medium (tetrahedra there)
roi = G.size().roi
G.mesh(
    os.path.join(OUT, "medium.msh"),
    element_type="Tet",
    element_size=8.0,
    medium=(roi[0] * 1.4, roi[1] * 1.4, 8.0),
    medium_element_size=16.0,
    verbosity=0,
)

# Dump the Gmsh geometry only (no meshing)
G.savegeo(os.path.join(OUT, "geometry.geo"))

# Export grain properties (ids, phases, orientations) for the FEM code
G.export_grain_props(os.path.join(OUT, "grains.csv"))

print("\nGenerated files:")
for f in sorted(os.listdir(OUT)):
    print(f"  {f:<18} {os.path.getsize(os.path.join(OUT, f)):>9} bytes")

# ------------------------------------------------- visualize with plot_mesh
# 2D mesh: surface elements colored by grain
fig, ax = plt.subplots(figsize=(7, 7))
plot_mesh(os.path.join(OUT, "periodic_x.msh"), ax=ax)
plt.show()

# 3D mesh with a medium: only the top faces (max z) are drawn by default
# (top_view=True), so the back faces (z=0) of the medium do not cover the ROI
fig, ax = plt.subplots(figsize=(7, 7))
plot_mesh(os.path.join(OUT, "medium.msh"), ax=ax)
plt.show()
