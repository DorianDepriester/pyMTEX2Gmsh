"""
==========
Quickstart
==========

Reconstruct the grains of a small synthetic EBSD map (built in-process with
MTEX, no download) and generate a conforming 2D triangular mesh with MTEX2Gmsh.

This example is executed at documentation build time (Sphinx-Gallery): the
output and the figure below are really produced by this code.
"""

import os

import matplotlib.pyplot as plt
import mtex

from mtex2gmsh import GmshGeo

OUT = "output"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- MTEX part
# Synthetic single-phase EBSD map (12x12 pixels); the CIF is shipped with mtex
cs = mtex.loadCIF("Al-Aluminum.cif")
ebsd = mtex.EBSDsquare(mtex.rotation.rand(12, 12), CSList=cs, dxy=(2.0, 2.0))
grains = mtex.calcGrains(ebsd)
print(f"{len(grains)} grains reconstructed")

# ------------------------------------------------------- meshable geometry
G = GmshGeo(grains)
print(G)
print("ROI size and EBSD resolution:", G.size())

# ------------------------------------------------------------------- meshing
# 2D triangular mesh with a prescribed element size
status = G.mesh(os.path.join(OUT, "quickstart_tri.msh"), element_type="Tri", element_size=8.0)
print("mesh status:", status, "->", os.path.join(OUT, "quickstart_tri.msh"))

# --------------------------------------------------------------- visualization
fig, ax = plt.subplots(figsize=(7, 7))
G.plot(ax)                   # B-spline segments (same entities as in the .geo)
G.plot_singular_points(ax)   # triple junctions, ROI corners, ...
ax.legend()
plt.show()
