"""
=================================
Choose element type for meshing
=================================
This example shows how one can set the element type to use for meshing
"""

import os
import matplotlib.pyplot as plt
import mtex
from mtex2gmsh import GmshGeo, plot_mesh

OUT = "output"  # Folder for generated files
os.makedirs(OUT, exist_ok=True)

##########################################
# Load EBSD data and reconstruct grains:
ebsd = mtex.mtexdata('small')   # Example provided by MTEX
grains = mtex.calcGrains(ebsd)


##########################################
# Construct the meshable geometry:
G = GmshGeo(grains)
print(G)

###########################################################
# Mesh the geometry with brick elements and size gradient:
fig, axs = plt.subplots(1, 3, figsize=(10, 5), tight_layout=True)
v = 0 # Set verbosity to 0 to skip messages
for i, element_type in enumerate(('wedge', 'hex', 'hexOnly')):
    print("meshing with " + element_type)
    file_name = "small_" + element_type + '.msh'
    msh = os.path.join(OUT, file_name)
    G.mesh(msh, element_size=200, element_type = element_type, verbosity = v)
    plot_mesh(msh, ax=axs[i])
    axs[i].set_title(element_type)
    axs[i].set_axis_off()

fig.show()
