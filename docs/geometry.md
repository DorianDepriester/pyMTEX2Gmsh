# Geometry and how it works

## Pipeline

1. `mtex.calcGrains(ebsd)` reconstructs the grains (`grain2d`, Voronoi-based).
2. `GmshGeo(grains)` splits every grain boundary at its singular points (triple
   junctions, ROI corners, ...) into B-spline segments (`compute_segments`,
   Euler paths of the boundary graph), shared segments being stored once.
3. `mesh()` writes a `.geo` file (OpenCASCADE kernel: `Point`/`BSpline`/`Line
   Loop`/`Plane Surface`, optional `Extrude`, physical groups, size fields) and
   runs Gmsh on it.

## Inspecting and editing the geometry

```python
G = GmshGeo(grains)

G.size()                 # GeoSize: number of grains, ROI size, EBSD resolution
G.segment_lengths()      # length of every B-spline segment
G.regularize(epsilon=None)   # collapse too-short segments (returns a new GmshGeo)
G.add_symmetry('x')      # mirror the geometry along x ('x', 'y' or 'both')
G.copy()                 # independent copy

G.plot()                       # draw the B-spline segments (matplotlib)
G.plot_singular_points()       # draw triple junctions, ROI corners, ...
G.plot_mesh('mesh.msh', output_file='mesh.png')   # draw a .msh mesh (per-grain colors), export PNG
```

`GmshGeo` supports single indexing to select grains: `G[5]` (6th grain, 0-based),
`G[[0, 2, 5]]`, `G['Forsterite']` (all grains of a phase).

```{note}
By default (`rectangular_roi=True`) the ROI border is snapped onto its bounding
rectangle with sharp corners, exactly like the Matlab toolbox. Pass
`rectangular_roi=False` to `GmshGeo(...)` to keep the raw MTEX border.
```
