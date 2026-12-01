# Quickstart

This page walks through a complete run on the `small` EBSD dataset shipped with
MTEX. The same pipeline is executed at documentation build time in
{doc}`/auto_gallery/plot_quickstart` — on a small synthetic dataset built
in-process, so that building the documentation requires no download.

## 1. Reconstruct the grains with MTEX

```python
import mtex

ebsd = mtex.mtexdata('small')              # example dataset shipped with MTEX
ebsd = ebsd[ebsd.isIndexed]                # remove unindexed points
grains = mtex.calcGrains(ebsd)             # grain2d reconstruction (Voronoi-based)
print(f"{len(grains)} grains reconstructed")
```

## 2. Build the Gmsh-readable geometry

```python
from mtex2gmsh import GmshGeo, plot_mesh

G = GmshGeo(grains)
print(G.size())        # number of grains and ROI size
```

## 3. Mesh it

```python
G.mesh('small.msh')                                          # 3D wedge mesh (default)
G.mesh('small_tri.msh', element_type='Tri', element_size=100)  # 2D triangular mesh
plot_mesh('small_tri.msh', output_file='small_tri.png')  # visualize the mesh, export a PNG
G.savegeo('geometry.geo')                  # dump only the Gmsh geometry
G.export_grain_props('grains.csv')         # grain ids, phases, Euler orientations
```

## 4. Plot the geometry

```python
G.plot()   # plot the B-spline geometry (matplotlib)
```

> **Note on the plot:** `G.plot()` draws each segment as its B-spline curve (the same
> `BSpline` entities written to the `.geo` file), so the plot matches the meshed
> geometry; 2-point segments are straight lines. The domain border is perfectly
> rectangular by design (same as the Matlab toolbox): `GmshGeo` snaps the ROI border
> onto its bounding rectangle and creates sharp corners (pass `rectangular_roi=False`
> to `GmshGeo(...)` to keep the raw border). The *internal* grain boundaries follow the
> MTEX grain-boundary edges exactly (verified edge-by-edge against
> `grains.boundary.F`), so the mesh conforms to the grains.

A complete runnable script (all meshing options) is provided in
{doc}`/auto_examples/example`.

## Selecting grains

`GmshGeo` supports single indexing to select grains: `G[5]` (6th grain, 0-based),
`G[[0, 2, 5]]`, `G['Forsterite']` (all grains of a phase).
