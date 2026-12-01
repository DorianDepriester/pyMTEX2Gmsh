"""
=================================
Add a medium surrounding the ROI
=================================
This example shows how to add a medium surrounding the Region of Interest (ROI)
"""

import os
import matplotlib.pyplot as plt
import mtex
from mtex2gmsh import GmshGeo, plot_mesh

OUT = "output"  # Folder for generated files
os.makedirs(OUT, exist_ok=True)

##########################################
# Load EBSD data and reconstruct grains
ebsd = mtex.mtexdata('titanium')   # Example provided by MTEX
grains = mtex.calcGrains(ebsd)


##########################################
# Construct the meshable geometry:
G = GmshGeo(grains.smoothBoundary())
print(G)

###########################################################
# Add the surrounding medium and mesh the geometry:
msh_file = os.path.join(OUT, "titanium_medium.msh")
v = 0 # Set verbosity to 0 to skip messages
G.mesh(msh_file, element_size = 40, medium = [2000, 2000, 200], medium_element_size = 180, verbosity = v)

##########################################
# Plot the mesh
fig, ax = plt.subplots(figsize=(7, 7))
plot_mesh(msh_file, ax=ax, show_axes=True)
plt.show()
