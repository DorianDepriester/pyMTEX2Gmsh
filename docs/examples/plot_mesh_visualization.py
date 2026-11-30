"""
==================
Mesh visualization
==================

After :meth:`~mtex2gmsh.GmshGeo.mesh` writes a ``.msh`` file,
:func:`~mtex2gmsh.plot_mesh` reads it back with the Gmsh SDK and draws it with
matplotlib: the surface elements are filled and colored by physical group
(i.e. by grain), and 3D meshes are shown as their outer skin projected on the
XY plane. Passing ``output_file`` exports the figure (PNG here).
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

# 2D triangular mesh, then visualize it and export a PNG
msh = os.path.join(OUT, "mesh_tri.msh")
G.mesh(msh, element_type="Tri", element_size=8.0, verbosity=0)
png = os.path.join(OUT, "mesh_tri.png")
plot_mesh(msh, output_file=png)
print("PNG exported to", png)

fig, ax = plt.subplots(figsize=(7, 7))
plot_mesh(msh, ax=ax)
plt.show()

# Same with the default 3D wedge mesh: the outer skin is drawn
msh3d = os.path.join(OUT, "mesh_wedge.msh")
G.mesh(msh3d, element_size=8.0, verbosity=0)
fig, ax = plt.subplots(figsize=(7, 7))
plot_mesh(msh3d, ax=ax)
plt.show()
