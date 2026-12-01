"""
==========
Quickstart
==========
Reconstruct the grains of a small synthetic EBSD map (built in-process with
MTEX, no download) and generate a conforming 2D triangular mesh with MTEX2Gmsh.
"""

import os
import matplotlib.pyplot as plt
import mtex
from mtex2gmsh import GmshGeo, plot_mesh

OUT = "output"
os.makedirs(OUT, exist_ok=True)

###########################################
# Import EBSD data and reconstruct grains:
ebsd = mtex.mtexdata('small')
grains = mtex.calcGrains(ebsd)
print(f"{len(grains)} grains reconstructed")

###########################################
# Convert grains to instance of GmshGeo:
G = GmshGeo(grains)
print(G)

###########################################
# Mesh the geometry:
msh_file = os.path.join(OUT, "small.msh")
status = G.mesh(msh_file)
print("mesh status:", status, "->", msh_file)

###############################################################
# Plot the grain, the geometry and the mesh in a single figure:
fig, axs = plt.subplots(1, 3, figsize=(10, 5), tight_layout=True)
mtex.plottingConvention.default('y↑→x')
mtex.plot(grains, parent=axs[0])
axs[0].set_title("grains")

G.plot(axs[1])
G.plot_singular_points(axs[1])   # triple junctions, ROI corners, ...
axs[1].legend()
axs[1].set_title("Meshed geometry")

plot_mesh(msh_file, ax=axs[2])
axs[2].set_title("Mesh")

plt.show()
