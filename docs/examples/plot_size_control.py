"""
======================
Per-grain size control
======================
This example shows how to control per-grain element size for meshing
"""
import os
import mtex
from mtex2gmsh import GmshGeo, LocalSize, plot_mesh
from matplotlib import pyplot as plt

OUT = "output"
os.makedirs(OUT, exist_ok=True)
mesh_file = os.path.join(OUT, "local_size.msh")

########################################
# Load EBSD data and reconstruct grains
ebsd = mtex.mtexdata("small")
grains = mtex.calcGrains(ebsd)
G = GmshGeo(grains)

########################################
# Consider a special grain of interest
grain_id = 8
grain_of_interest = grains[grains.id == grain_id]

##########################################################
# Let say that one wants to refine the mesh in this grain:
global_size = 100
local_size = LocalSize(grain_id, 10, 0.2)  # size 10 at GBs with 0.2 slope
v = 0   # Set verbosity to 0 to skip messages
G.mesh(mesh_file, element_size=global_size, local_size=local_size, verbosity=v)

########################################
# Plot the grains (grain of interest highlighted) next to the mesh:
fig, axs = plt.subplots(1,2, tight_layout=True)
mtex.plottingConvention.default('y↑→x')
mtex.plot(grains, parent=axs[0])
mtex.plot(grain_of_interest.boundary, lineWidth=2, parent=axs[0])
plot_mesh(mesh_file, ax=axs[1])

plt.show()