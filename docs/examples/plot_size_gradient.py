"""
=================================
Use size gradient for meshing
=================================
This example shows how to mesh the medium with increasing element size with increase distance
from the grain boundaries (a.k.a size gradient)
"""

import os
import matplotlib.pyplot as plt
import mtex
from mtex2gmsh import GmshGeo, plot_mesh

OUT = "output"  # Folder for generated files
os.makedirs(OUT, exist_ok=True)

##########################################
# Load EBSD data and reconstruct grains:
ebsd = mtex.mtexdata('twins')   # Example provided by MTEX
grains = mtex.calcGrains(ebsd)


##########################################
# Construct the meshable geometry:
G = GmshGeo(grains.smoothBoundary())
print(G)

###########################################################
# Mesh the geometry with brick elements and size gradient:
msh_file = os.path.join(OUT, "twins_gradient.msh")
v = 0 # Set verbosity to 0 to skip messages
G.mesh(msh_file, element_size = 0.2, gradient = 0.5, element_type='Brick', verbosity = v)

##########################################
# Plot the mesh:
fig, ax = plt.subplots(figsize=(7, 7))
plot_mesh(msh_file, ax=ax)
plt.show()
